try:
    from .boilerplate_hider.plugin import register as _r

    _r()
except ImportError:
    pass
