"""Model adapters.  Built in: geneformer, scgpt, scfoundation, tgpt, nicheformer, uce.  Add a model with @register on an Adapter subclass."""
from .base import Adapter, get, register, registered
from . import geneformer, scgpt, scfoundation, tgpt, nicheformer, uce    # noqa: F401  (registration)

__all__ = ['Adapter', 'get', 'register', 'registered']
