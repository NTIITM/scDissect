"""Model adapters.  Built in: geneformer, scgpt, scfoundation, nicheformer.  Add a model with @register on an Adapter subclass."""
from .base import Adapter, get, register, registered
from . import geneformer, scgpt, scfoundation, nicheformer    # noqa: F401  (registration)

__all__ = ['Adapter', 'get', 'register', 'registered']
