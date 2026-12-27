import os
import re
import numpy as np
import faiss
import networkx as nx
from sentence_transformers import SentenceTransformer

DEFAULT_MD_PATH = "data/schemes.md"

class HybridRAGPipeline:
    def __init__(self, md_path: str = DEFAULT_MD_PATH, model_name: str = "all-MiniLM-L6-v2"):
        self.md_path = md_path
        if not os.path.exists(self.md_path):
            raise FileNotFoundError(
                f"{self.md_path} not found. Run `python scraper.py` first."
            )

        with open(self.md_path, "r", encoding="utf-8") as f:
            self.raw_text = f.read()

        self.embedder = SentenceTransformer(model_name)
        self.chunks = self._chunk_markdown(self.raw_text)
        self.index = self._build_faiss_index(self.chunks)
        self.graph = self._build_knowledge_graph()

    def _chunk_markdown(self, text: str, chunk_size: int = 750, overlap: int = 120) -> list[str]:
        paragraphs = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
        chunks, current = [], ""

        for para in paragraphs:
            if len(current) + len(para) <= chunk_size:
                current = f"{current}\n\n{para}".strip()
            else:
                if current:
                    chunks.append(current)
                tail = current[-overlap:] if len(current) > overlap else ""
                current = f"{tail}\n\n{para}".strip()

        if current:
            chunks.append(current)
        return chunks

    def _build_faiss_index(self, chunks: list[str]) -> faiss.IndexFlatIP:
        embeddings = self.embedder.encode(chunks, normalize_embeddings=True)
        embeddings = np.asarray(embeddings, dtype="float32")
        index = faiss.IndexFlatIP(embeddings.shape[1])
        index.add(embeddings)
        return index

    def _build_knowledge_graph(self) -> nx.DiGraph:
        """
        Builds a Knowledge Graph capturing entities & relationships from the TNAU paddy schemes.
        Also dynamically links any scraped scheme mentions found in schemes.md.
        """
        G = nx.DiGraph()

        triples = [
            # Seed Multiplication Scheme of Paddy
            ("Seed Multiplication Scheme of Paddy", "HAS_SUBSIDY", "Premium of Rs.2/- per kg for Certified class seeds", "scheme", "subsidy"),
            ("Seed Multiplication Scheme of Paddy", "ELIGIBLE_FOR", "Preference to farm women groups and Farmers Interest Groups", "scheme", "eligibility"),
            ("Seed Multiplication Scheme of Paddy", "IMPLEMENTED_BY", "Assistant Seed Officer", "scheme", "official"),

            # Seed Village Scheme
            ("Seed Village Scheme", "HAS_SUBSIDY", "Distribution of Foundation/Certified paddy seeds at 50% cost", "scheme", "subsidy"),
            ("Seed Village Scheme", "ELIGIBLE_FOR", "All farmers willing to produce quality seeds for own use and distribution", "scheme", "eligibility"),
            ("Seed Village Scheme", "IMPLEMENTED_BY", "Assistant Agricultural Officer (Village Level)", "scheme", "official"),

            # TN-IAMWARM
            ("IAMWARM (Paddy SRI)", "HAS_SUBSIDY", "100% subsidy or Rs.6,000/- per 1 ha demonstration", "scheme", "subsidy"),
            ("IAMWARM (Paddy SRI)", "ELIGIBLE_FOR", "All farmers through Water Users Association in Phase I, II, III", "scheme", "eligibility"),
            ("IAMWARM (Paddy SRI)", "IMPLEMENTED_BY", "Assistant Agricultural Officer (Village Level)", "scheme", "official"),

            # NFSM Rice
            ("National Food Security Mission (NFSM) - Rice", "OPERATES_IN", "Nagapattinam, Pudukkottai, Ramnad, Sivaganga, and Tiruvarur districts", "scheme", "district"),
            ("National Food Security Mission (NFSM) - Rice", "HAS_SUBSIDY", "Improved package of practice demo: Rs.2,500/0.4 ha or 50% cost", "scheme", "subsidy"),
            ("National Food Security Mission (NFSM) - Rice", "HAS_SUBSIDY", "SRI & Hybrid rice demo: Rs.3,000/0.4 ha or 50% cost", "scheme", "subsidy"),
            ("National Food Security Mission (NFSM) - Rice", "HAS_SUBSIDY", "Hybrid rice seed production incentive: Rs.1,000/qtl", "scheme", "subsidy"),
            ("National Food Security Mission (NFSM) - Rice", "HAS_SUBSIDY", "Hybrid rice seed distribution subsidy: Rs.2,000/qtl or 50% cost", "scheme", "subsidy"),
            ("National Food Security Mission (NFSM) - Rice", "HAS_SUBSIDY", "Micro nutrients / Bio-pesticides / Plant protection: Rs.500/ha or 50% cost", "scheme", "subsidy"),
            ("National Food Security Mission (NFSM) - Rice", "HAS_SUBSIDY", "Conoweeder and farm implements: Rs.3,000/implement or 50% cost", "scheme", "subsidy"),
            ("National Food Security Mission (NFSM) - Rice", "HAS_SUBSIDY", "Transplanter distribution: Rs.70,000/- or 50% cost", "scheme", "subsidy"),
            ("National Food Security Mission (NFSM) - Rice", "ELIGIBLE_FOR", "All farmers in NFSM Rice districts; max 5 ha per farmer", "scheme", "eligibility"),
            ("National Food Security Mission (NFSM) - Rice", "ELIGIBLE_FOR", "Allocation: 33% SF/MF/Women, 16% SC, 8% ST farmers", "scheme", "eligibility"),
            ("National Food Security Mission (NFSM) - Rice", "IMPLEMENTED_BY", "Assistant Agricultural Officer (Village Level)", "scheme", "official"),
            ("National Food Security Mission (NFSM) - Rice", "IMPLEMENTED_BY", "Assistant Seed Officer / Deputy Agricultural Officer / Agricultural Officer (Block Level)", "scheme", "official"),
            ("National Food Security Mission (NFSM) - Rice", "IMPLEMENTED_BY", "Assistant Director of Agriculture (Block Level)", "scheme", "official"),
            ("National Food Security Mission (NFSM) - Rice", "IMPLEMENTED_BY", "Joint Director of Agriculture (District Level)", "scheme", "official"),

            # Agricultural Mechanisation Programme
            ("Agricultural Mechanisation Programme", "HAS_SUBSIDY", "25% of machinery cost or GoI ceiling limit (whichever is less)", "scheme", "subsidy"),
            ("Agricultural Mechanisation Programme", "COVERS", "Tractors, Power Tillers, Paddy Transplanters, Reapers, Rotavators", "scheme", "component"),
            ("Agricultural Mechanisation Programme", "IMPLEMENTED_BY", "Chief Engineer, Agricultural Engineering Department (Nandanam, Chennai)", "scheme", "official"),
        ]

        for src, rel, dst, src_type, dst_type in triples:
            G.add_node(src, node_type=src_type)
            G.add_node(dst, node_type=dst_type)
            G.add_edge(src, dst, relation=rel)

        # Dynamically attach any additional "Rs. X" subsidy patterns found in schemes.md
        for line in self.raw_text.splitlines():
            if "Rs." in line and len(line) < 180:
                cleaned = re.sub(r"[#*|`]+", "", line).strip()
                if cleaned and "scheme" in cleaned.lower():
                    G.add_node("Scraped Scheme Reference", node_type="scheme")
                    G.add_node(cleaned, node_type="scraped_fact")
                    G.add_edge("Scraped Scheme Reference", cleaned, relation="MENTIONS")

        return G

    def vector_retrieve(self, query: str, top_k: int = 4) -> list[dict]:
        q_emb = self.embedder.encode([query], normalize_embeddings=True)
        q_emb = np.asarray(q_emb, dtype="float32")
        scores, indices = self.index.search(q_emb, top_k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx != -1:
                results.append({
                    "chunk_id": int(idx),
                    "score": float(score),
                    "content": self.chunks[idx],
                })
        return results

    def kg_retrieve(self, query: str, max_facts: int = 12) -> list[str]:
        query_tokens = set(re.findall(r"\w+", query.lower())) - {
            "the", "and", "for", "with", "what", "who", "how", "are", "under", "about", "paddy", "scheme", "schemes"
        }

        matched_facts = []
        for u, v, data in self.graph.edges(data=True):
            edge_text = f"{u} {data['relation']} {v}".lower()
            if any(tok in edge_text for tok in query_tokens if len(tok) > 2):
                matched_facts.append(f"({u}) --[{data['relation']}]--> ({v})")

        # Deduplicate while preserving order
        seen = set()
        unique_facts = []
        for fact in matched_facts:
            if fact not in seen:
                seen.add(fact)
                unique_facts.append(fact)

        return unique_facts[:max_facts]

    def retrieve(
        self,
        query: str,
        use_vector: bool = True,
        use_kg: bool = True,
        top_k: int = 4,
    ) -> dict:
        vector_hits = self.vector_retrieve(query, top_k=top_k) if use_vector else []
        kg_facts = self.kg_retrieve(query) if use_kg else []

        context_parts = []
        if kg_facts:
            context_parts.append(
                "### Knowledge Graph Facts (Entities & Relationships)\n"
                + "\n".join(f"- {f}" for f in kg_facts)
            )
        if vector_hits:
            context_parts.append(
                "### Retrieved Document Chunks (Vector RAG)\n"
                + "\n\n".join(
                    f"[Chunk {h['chunk_id']} | Score: {h['score']:.3f}]\n{h['content']}"
                    for h in vector_hits
                )
            )

        return {
            "context": "\n\n".join(context_parts),
            "vector_hits": vector_hits,
            "kg_facts": kg_facts,
        }