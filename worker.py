import base64
import hashlib
import io
import math
import os
import re
import threading
import time
import uuid
import warnings
from typing import Dict, List, Optional

import urllib3

urllib3.disable_warnings(urllib3.exceptions.NotOpenSSLWarning)
warnings.filterwarnings("ignore")

os.environ["TOKENIZERS_PARALLELISM"] = "false"


def _parse_positive_int(name: str, default: int) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return max(1, int(raw))
    except ValueError:
        return default


# BLAS/OpenMP: выставляем до import torch, иначе MKL не подхватит.
# На CPU раньше было жёстко 1 поток — из‑за этого LM forward на rugpt3small очень долгий.
_default_cpu = min(8, max(2, os.cpu_count() or 4))
_cpu_threads = _parse_positive_int("TORCH_CPU_THREADS", _default_cpu)
os.environ["OMP_NUM_THREADS"] = str(_cpu_threads)
os.environ["MKL_NUM_THREADS"] = str(_cpu_threads)

import torch
from langchain_text_splitters import RecursiveCharacterTextSplitter
from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import UnexpectedResponse
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    FilterSelector,
    MatchValue,
    MatchAny,
    PointStruct,
    QueryRequest,
    SparseVector,
    SparseVectorParams,
    VectorParams,
)
from sentence_transformers import SentenceTransformer

# Стоп-слова и каскадная классификация заимствований — в cascade.py
# (единственный источник истины по типам exact/paraphrase/semantic).
from comparison_scope import comparison_categories, normalize_category_slug
from cascade import (
    DEFAULT_PARAPHRASE_THRESHOLD,
    classify_match,
    is_junk_chunk,
    min_shared_lemmas,
    paraphrase_similarity,
    pick_earliest_hit,
    shared_content_count,
)


def _term_id(token: str) -> int:
    # Стабильный 32-битный id термина для разреженного вектора Qdrant.
    # Встроенный hash() не годится: он меняется между запусками процесса.
    return int.from_bytes(hashlib.blake2b(token.encode("utf-8"), digest_size=4).digest(), "big")


class AntiPlagiarismWorker:
    # Имена векторов в коллекции Qdrant (гибридный поиск):
    # dense — семантический эмбеддинг (рерайт, перефраз, межъязыковые заимствования),
    # lexical — разреженный BM25-подобный вектор (дословное копирование, редкие
    # термины, ФИО, номера ГОСТов) с объяснимым сигналом «совпали конкретные слова».
    DENSE_VECTOR = "dense"
    LEXICAL_VECTOR = "lexical"

    def __init__(
        self,
        qdrant_host: str = "localhost",
        qdrant_port: int = 6333,
        collection_name: str = "university_docs",
    ):
        # Единственный ML-worker разделяется между запросами (api_server → threadpool).
        # Модель PyTorch и клиент Qdrant не рассчитаны на конкурентный доступ, поэтому
        # тяжёлый анализ сериализуется этим локом (эффективная конкурентность = 1).
        self._process_lock = threading.Lock()
        requested_device = os.getenv("DEVICE", "auto").strip().lower()
        if requested_device not in {"auto", "cpu", "cuda"}:
            requested_device = "auto"

        if requested_device == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError(
                    "DEVICE=cuda requested but CUDA is not available in this runtime. "
                    "Install CUDA-enabled PyTorch and run the container with GPU access."
                )
            self.device = "cuda"
        elif requested_device == "cpu":
            self.device = "cpu"
        else:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"

        if self.device == "cpu":
            torch.set_num_threads(_cpu_threads)

        # Семантика: deepvk/USER2-base, 768 измерений. При записи в базу — search_document,
        # при поиске — search_query. Порог косинуса подбирается отдельно от bge-m3.
        self.embedding_model_name = os.getenv("EMBEDDING_MODEL", "deepvk/USER2-base").strip()

        # Порог косинусной близости USER2-base. Старый порог 0.90 от bge-m3 сюда не переносится.
        self.qdrant_score_threshold = float(os.getenv("QDRANT_SCORE_THRESHOLD", "0.89"))

        # Порог лексического косинуса по леммам. Оба вектора L2-нормированы.
        self.lexical_score_threshold = float(os.getenv("LEXICAL_SCORE_THRESHOLD", "0.76"))

        # Порог Жаккара 3-грамм смысловых слов для тира «перефраз» каскада.
        self.paraphrase_threshold = float(
            os.getenv("PARAPHRASE_THRESHOLD", str(DEFAULT_PARAPHRASE_THRESHOLD))
        )

        self.encoder = SentenceTransformer(self.embedding_model_name, device=self.device)
        self.text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)

        # Детектор ИИ — классификатор ModernBERT. AI_ENABLED=false не грузит модель.
        self.ai_detector = None
        if os.getenv("AI_ENABLED", "true").strip().lower() not in {"0", "false", "no"}:
            from ai_detector import AiTextDetector

            self.ai_detector = AiTextDetector()
            print(
                f"AI detector: {self.ai_detector.spec.get('file')} "
                f"threshold={self.ai_detector.threshold} scale={self.ai_detector.scale}",
                flush=True,
            )

        # Справочная естественность лексики. Ошибка загрузки не останавливает поиск.
        self.naturalness = None
        if os.getenv("LEXICAL_NATURALNESS_ENABLED", "true").strip().lower() not in {"0", "false", "no"}:
            try:
                from naturalness import LexicalNaturalness

                self.naturalness = LexicalNaturalness()
                print("Lexical naturalness model loaded", flush=True)
            except Exception as exc:
                print(f"Lexical naturalness disabled: {exc}", flush=True)

        self.qdrant = QdrantClient(
            url=f"http://{qdrant_host}:{qdrant_port}", prefer_grpc=False, timeout=30.0
        )
        self.collection_name = collection_name
        self._ensure_qdrant_collection()

    def _ensure_qdrant_collection(self) -> None:
        """
        The API relies on Qdrant for similarity search. If the expected collection
        does not exist, Qdrant returns 404 and the API replies 500.
        Create the collection at startup to make the service self-contained.
        """
        # Qdrant may still be booting when the analysis container starts.
        last_err: Exception | None = None
        vector_size = int(self.encoder.get_sentence_embedding_dimension())
        for _ in range(30):
            try:
                existing = {c.name for c in self.qdrant.get_collections().collections}
                if self.collection_name in existing:
                    # Коллекция есть — проверяем совместимость схемы. Несовпадение
                    # размера вектора или отсутствие lexical не приводит к удалению:
                    # сервис останавливается, старая коллекция остаётся для отката.
                    current_size = None
                    info = self.qdrant.get_collection(self.collection_name)
                    dense_cfg = info.config.params.vectors
                    if isinstance(dense_cfg, dict):
                        dense_params = dense_cfg.get(self.DENSE_VECTOR)
                        current_size = dense_params.size if dense_params else None
                    sparse_cfg = info.config.params.sparse_vectors or {}
                    has_lexical = self.LEXICAL_VECTOR in sparse_cfg
                    if current_size == vector_size and has_lexical:
                        return
                    raise RuntimeError(
                        f"Коллекция Qdrant {self.collection_name!r} не подходит "
                        f"(dense {current_size}, нужно {vector_size}, lexical={has_lexical}). "
                        "Она не удаляется. Задайте новое имя QDRANT_COLLECTION и переиндексируйте работы."
                    )

                self.qdrant.create_collection(
                    collection_name=self.collection_name,
                    vectors_config={
                        self.DENSE_VECTOR: VectorParams(
                            size=vector_size, distance=Distance.COSINE
                        )
                    },
                    sparse_vectors_config={self.LEXICAL_VECTOR: SparseVectorParams()},
                )
                return
            except RuntimeError:
                raise
            except Exception as e:  # includes connection errors / Qdrant not ready yet
                last_err = e
                time.sleep(1)

        if last_err:
            raise RuntimeError(f"Qdrant is not ready: {last_err}") from last_err

    def extract_real_text(self, text_input: str) -> str:
        if not isinstance(text_input, str) or not text_input.startswith("FILE_BASE64|"):
            return text_input
        try:
            parts = text_input.split("|", 2)
            if len(parts) != 3:
                return text_input
            _, ext, b64_data = parts
            file_bytes = base64.b64decode(b64_data)
            file_stream = io.BytesIO(file_bytes)
            if ext.lower() == "pdf":
                from pypdf import PdfReader

                reader = PdfReader(file_stream)
                extracted = "\n".join(
                    [page.extract_text() or "" for page in reader.pages]
                )
                return extracted.strip()
            elif ext.lower() in ["docx", "doc"]:
                import docx

                doc = docx.Document(file_stream)
                extracted = "\n".join([p.text for p in doc.paragraphs])
                return extracted.strip()
        except Exception as e:
            # Пробрасываем ошибку (api_server отдаст 400): раньше здесь
            # возвращалась строка-заглушка, которая индексировалась как текст
            # документа — и все последующие битые файлы «совпадали» с ней на 100%.
            raise ValueError(f"Не удалось извлечь текст из файла: {e}") from e
        return text_input

    def _lexical_sparse(self, text: str) -> Optional[SparseVector]:
        """
        Разреженный лексический вектор чанка для гибридного поиска.

        BM25-подобное взвешивание без корпусной IDF: sublinear TF (1 + ln tf)
        плюс отбрасывание стоп-слов, затем L2-нормировка. Скалярное произведение
        двух таких векторов — косинус в [0..1], интерпретируемый как доля
        лексического пересечения: 1.0 у дословной копии. Возвращает None, если
        в чанке не осталось значимых слов (тогда работает только dense-сигнал).
        """
        from lemmas import lemma_counts

        counts = lemma_counts(text)
        if not counts:
            return None
        weights: Dict[int, float] = {}
        for token, tf in counts.items():
            # Коллизии 32-битного хеша на объёме словаря одного чанка пренебрежимы.
            weights[_term_id(token)] = 1.0 + math.log(tf)
        norm = math.sqrt(sum(w * w for w in weights.values()))
        indices = sorted(weights)
        return SparseVector(indices=indices, values=[weights[i] / norm for i in indices])

    def _build_comparison_filter(
        self,
        document_id: Optional[int],
        filename: str,
        category: str,
        institution_id: Optional[str],
        user_id: Optional[str] = None,
        exclude_document_ids: Optional[List[int]] = None,
    ) -> Filter:
        """
        Сравниваем только с чужими работами того же вуза/типа.
        Исключаем: текущий документ, все документы того же user_id,
        и явный список exclude_document_ids (для старых точек без user_id в payload).
        """
        must_not: List[FieldCondition] = []
        if document_id is not None:
            must_not.append(
                FieldCondition(key="document_id", match=MatchValue(value=document_id))
            )
        else:
            must_not.append(
                FieldCondition(key="filename", match=MatchValue(value=filename))
            )

        uid = (user_id or "").strip()
        if uid:
            must_not.append(
                FieldCondition(key="user_id", match=MatchValue(value=uid))
            )

        extra_ids = [
            int(x)
            for x in (exclude_document_ids or [])
            if isinstance(x, (int, float)) and int(x) > 0 and int(x) != document_id
        ]
        # Unique, capped — Qdrant MatchAny on huge lists is costly
        extra_ids = sorted(set(extra_ids))[:500]
        if extra_ids:
            must_not.append(
                FieldCondition(key="document_id", match=MatchAny(any=extra_ids))
            )

        must: List[FieldCondition] = []
        inst = (institution_id or "").strip()
        if inst:
            must.append(
                FieldCondition(key="institution_id", match=MatchValue(value=inst))
            )

        pool = comparison_categories(category)
        # None: SEO work, compare with every category of this institution.
        # Site categories never include "seo", so those works stay out of the site pool.
        if pool is None:
            pass
        elif len(pool) == 1:
            must.append(FieldCondition(key="category", match=MatchValue(value=pool[0])))
        else:
            must.append(FieldCondition(key="category", match=MatchAny(any=pool)))

        return Filter(must=must, must_not=must_not)

    def process_text(
        self,
        text: str,
        filename: str,
        verbose: bool = True,
        document_id: Optional[int] = None,
        category: Optional[str] = None,
        institution_id: Optional[str] = None,
        user_id: Optional[str] = None,
        exclude_document_ids: Optional[List[int]] = None,
    ) -> Dict:
        # Сериализуем доступ к общей ML-модели и клиенту Qdrant (см. self._process_lock).
        with self._process_lock:
            return self._process_text_locked(
                text,
                filename,
                verbose,
                document_id,
                category,
                institution_id,
                user_id,
                exclude_document_ids,
            )

    def _process_text_locked(
        self,
        text: str,
        filename: str,
        verbose: bool = True,
        document_id: Optional[int] = None,
        category: Optional[str] = None,
        institution_id: Optional[str] = None,
        user_id: Optional[str] = None,
        exclude_document_ids: Optional[List[int]] = None,
    ) -> Dict:
        norm_category = normalize_category_slug(category or "uncategorized")
        norm_institution = (institution_id or "").strip() or None
        norm_user_id = (user_id or "").strip() or None
        actual_text = self.extract_real_text(text)
        chunks = [chunk for chunk in self.text_splitter.split_text(actual_text) if not is_junk_chunk(chunk)]
        if not chunks:
            return {
                "plagiarism_percent": 0.0,
                "ai_percent": 0.0,
                "lexical_naturalness": None,
                "parsed_text": actual_text,
                "semantic_matches": [],
            }
        if verbose:
            print(f"Analysis {filename[:20]}... (chunks: {len(chunks)})")
        ai_percent = self.ai_detector.percent(actual_text) if self.ai_detector is not None else 0.0
        lexical_naturalness = None
        if self.naturalness is not None:
            try:
                lexical_naturalness = self.naturalness.score(actual_text)
            except Exception as exc:
                print(f"Lexical naturalness failed: {exc}", flush=True)
        query_vectors = self._embed(chunks, "search_query")
        document_vectors = self._embed(chunks, "search_document")
        sparse_vectors = [self._lexical_sparse(chunk) for chunk in chunks]
        search_filter = self._build_comparison_filter(
            document_id,
            filename,
            norm_category,
            norm_institution,
            user_id=norm_user_id,
            exclude_document_ids=exclude_document_ids,
        )
        if document_id is not None:
            self_condition = FieldCondition(
                key="document_id", match=MatchValue(value=document_id)
            )
        else:
            self_condition = FieldCondition(
                key="filename", match=MatchValue(value=filename)
            )
        # Гибридный поиск: на каждый чанк — dense-запрос (семантика, рерайт) и
        # lexical-запрос (дословное совпадение). Чанк считается заимствованным,
        # если сработал хотя бы один сигнал. with_payload=True: нужен payload
        # найденного чанка, чтобы атрибутировать совпадение к работе-источнику.
        requests = []
        request_map = []  # (индекс чанка, тип сигнала) для разбора батч-ответа
        for i, vec in enumerate(query_vectors):
            requests.append(
                QueryRequest(
                    query=vec,
                    using=self.DENSE_VECTOR,
                    limit=10,
                    score_threshold=self.qdrant_score_threshold,
                    with_payload=True,
                    filter=search_filter,
                )
            )
            request_map.append((i, "semantic"))
        for i, sparse in enumerate(sparse_vectors):
            if sparse is not None:
                requests.append(
                    QueryRequest(
                        query=sparse,
                        using=self.LEXICAL_VECTOR,
                        limit=10,
                        score_threshold=self.lexical_score_threshold,
                        with_payload=True,
                        filter=search_filter,
                    )
                )
                request_map.append((i, "lexical"))
        try:
            batch_search_results = self.qdrant.query_batch_points(
                collection_name=self.collection_name, requests=requests
            )
        except UnexpectedResponse as e:
            # Most common production issue: collection was deleted or never created.
            if getattr(e, "status_code", None) == 404:
                self._ensure_qdrant_collection()
                batch_search_results = self.qdrant.query_batch_points(
                    collection_name=self.collection_name, requests=requests
                )
            else:
                raise
        # Из равных по оценке попаданий берём самую раннюю работу.
        chunk_hits: List[Dict[str, object]] = [{} for _ in chunks]
        for (chunk_idx, kind), qdrant_res in zip(request_map, batch_search_results):
            chosen = pick_earliest_hit(qdrant_res.points)
            if chosen is not None:
                chunk_hits[chunk_idx][kind] = chosen
        plagiarized_chunks = 0
        points_to_insert = []
        # Аггрегация совпадений по работам-источникам: dense ловит глубокий рерайт
        # (смысл совпал, слов нет), lexical — дословное копирование; оба указывают,
        # ИЗ КАКОЙ работы заимствовано.
        matches_by_source: Dict[str, dict] = {}
        for chunk_idx, (chunk_text, vector, sparse) in enumerate(
            zip(chunks, document_vectors, sparse_vectors)
        ):
            hits = chunk_hits[chunk_idx]
            counted_sources = set()
            for kind, score_field in (
                ("semantic", "max_score"),
                ("lexical", "max_lexical_score"),
            ):
                top = hits.get(kind)
                if top is None:
                    continue
                payload = top.payload or {}
                if kind == "lexical":
                    matched_text = payload.get("text")
                    matched_text = matched_text if isinstance(matched_text, str) else ""
                    if shared_content_count(chunk_text, matched_text) < min_shared_lemmas():
                        continue
                src_key = str(
                    payload.get("document_id")
                    if payload.get("document_id") is not None
                    else payload.get("filename") or "unknown"
                )
                agg = matches_by_source.setdefault(
                    src_key,
                    {
                        "document_id": payload.get("document_id"),
                        "filename": payload.get("filename"),
                        "matched_chunks": 0,
                        "max_score": 0.0,
                        "max_lexical_score": 0.0,
                        "paraphrase_score": 0.0,
                        "sample": "",
                    },
                )
                if src_key not in counted_sources:
                    agg["matched_chunks"] += 1
                    counted_sources.add(src_key)
                score = float(top.score or 0.0)
                if score > agg[score_field]:
                    agg[score_field] = round(score, 4)
                    if kind == "semantic" or not agg["sample"]:
                        agg["sample"] = chunk_text[:300]
                # Сигнал «перефраз» для каскада: пересечение смысловых 3-грамм
                # проверяемого чанка и текста найденного чанка-источника.
                matched_body = payload.get("text")
                if isinstance(matched_body, str) and matched_body:
                    p_score = paraphrase_similarity(chunk_text, matched_body)
                    if p_score > agg["paraphrase_score"]:
                        agg["paraphrase_score"] = round(p_score, 4)
            if counted_sources:
                plagiarized_chunks += 1
            point_vector: Dict[str, object] = {self.DENSE_VECTOR: vector}
            if sparse is not None:
                point_vector[self.LEXICAL_VECTOR] = sparse
            points_to_insert.append(
                PointStruct(
                    id=str(uuid.uuid4()),
                    vector=point_vector,
                    payload={
                        "document_id": document_id,
                        "filename": filename,
                        "text": chunk_text,
                        "category": norm_category,
                        "institution_id": norm_institution,
                        "user_id": norm_user_id,
                    },
                )
            )
        if points_to_insert:
            # Переиндексация без дубликатов: старые чанки этого документа
            # удаляются, иначе каждый повторный анализ раздувает коллекцию.
            # Удаляем только по document_id — по filename опасно (несколько
            # разных документов могут разделять имя вроде "document.txt").
            if document_id is not None:
                self.qdrant.delete(
                    collection_name=self.collection_name,
                    points_selector=FilterSelector(
                        filter=Filter(must=[self_condition])
                    ),
                )
            self.qdrant.upsert(
                collection_name=self.collection_name, points=points_to_insert
            )
        plagiarism_percent = round((plagiarized_chunks / len(chunks)) * 100, 2)
        semantic_matches: List[dict] = sorted(
            matches_by_source.values(),
            key=lambda m: (
                -m["matched_chunks"],
                -max(m["max_score"], m["max_lexical_score"]),
                int(m["document_id"] or 10**12),
            ),
        )
        # Каскадная классификация источников (единственный источник истины):
        # exact → paraphrase → semantic, см. cascade.py.
        by_type = {"exact": 0, "paraphrase": 0, "semantic": 0}
        for match in semantic_matches:
            match["match_type"] = classify_match(
                match["max_lexical_score"],
                match["paraphrase_score"],
                self.lexical_score_threshold,
                self.paraphrase_threshold,
            )
            by_type[match["match_type"]] += 1
        return {
            "plagiarism_percent": plagiarism_percent,
            "ai_percent": ai_percent,
            "lexical_naturalness": lexical_naturalness,
            "parsed_text": actual_text,
            "semantic_matches": semantic_matches,
            "by_type": by_type,
        }

    def _embed(self, texts: List[str], prompt_name: str) -> List[list]:
        kwargs = dict(batch_size=16, show_progress_bar=False, normalize_embeddings=True)
        try:
            encoded = self.encoder.encode(texts, prompt_name=prompt_name, **kwargs)
        except TypeError:
            encoded = self.encoder.encode(texts, **kwargs)
        return encoded.tolist()

    def index_text(
        self,
        text: str,
        filename: str,
        document_id: Optional[int] = None,
        category: Optional[str] = None,
        institution_id: Optional[str] = None,
        user_id: Optional[str] = None,
    ) -> Dict:
        """Только записать векторы работы. Поиск и детектор ИИ не запускаются."""
        norm_category = normalize_category_slug(category or "uncategorized")
        norm_institution = (institution_id or "").strip() or None
        norm_user_id = (user_id or "").strip() or None
        actual_text = self.extract_real_text(text)
        chunks = [chunk for chunk in self.text_splitter.split_text(actual_text) if not is_junk_chunk(chunk)]
        if not chunks or document_id is None:
            return {"indexed_chunks": 0}
        vectors = self._embed(chunks, "search_document")
        sparse_vectors = [self._lexical_sparse(chunk) for chunk in chunks]
        points = []
        for chunk_text, vector, sparse in zip(chunks, vectors, sparse_vectors):
            point_vector: Dict[str, object] = {self.DENSE_VECTOR: vector}
            if sparse is not None:
                point_vector[self.LEXICAL_VECTOR] = sparse
            points.append(
                PointStruct(
                    id=str(uuid.uuid4()),
                    vector=point_vector,
                    payload={
                        "document_id": document_id,
                        "filename": filename,
                        "text": chunk_text,
                        "category": norm_category,
                        "institution_id": norm_institution,
                        "user_id": norm_user_id,
                    },
                )
            )
        self_condition = FieldCondition(key="document_id", match=MatchValue(value=document_id))
        self.qdrant.delete(
            collection_name=self.collection_name,
            points_selector=FilterSelector(filter=Filter(must=[self_condition])),
        )
        self.qdrant.upsert(collection_name=self.collection_name, points=points)
        return {"indexed_chunks": len(points)}
