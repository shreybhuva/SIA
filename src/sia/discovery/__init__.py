"""Discovery Copilot package (RBAC pre-filter, query decomposition, hybrid retrieval, rerank)."""

from sia.discovery.acl import can_access, filter_accessible_assets, load_users
from sia.discovery.decomposer import decompose_query
from sia.discovery.reranker import RerankedCandidate, rerank_and_diversify
from sia.discovery.retriever import RetrievalCandidate, retrieve_candidates
from sia.discovery.service import DiscoveryService

__all__ = [
    "DiscoveryService",
    "RerankedCandidate",
    "RetrievalCandidate",
    "can_access",
    "decompose_query",
    "filter_accessible_assets",
    "load_users",
    "rerank_and_diversify",
    "retrieve_candidates",
]
