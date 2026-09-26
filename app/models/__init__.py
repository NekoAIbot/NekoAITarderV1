# Lazy import of model functions to avoid sklearn/pandas dependency at import time
from ._model_proxy import _ModelProxy

def get_momentum_model():
    from .momentum_model import MomentumModel
    return MomentumModel

def get_model_id():
    from .ai_model import get_model_id as _gm
    return _gm()

def get_model_version():
    from .ai_model import get_model_version as _gmv
    return _gmv()

def get_bundle_path():
    from .ai_model import get_bundle_path as _gbp
    return _gbp()

def get_regime_models():
    from .ai_model import get_regime_models as _grm
    return _grm()

def predict_symbol(symbol, df, panel_features=None):
    from .ai_model import predict_symbol as _ps
    return _ps(symbol, df, panel_features)

def load_production_model():
    from .ai_model import get_regime_models as _grm, get_model_id as _gid, get_model_version as _gmv, get_bundle_path as _gbp
    _grm()  # triggers bundle load
    models_dict = dict(_grm())
    print(f"[DEBUG load_production_model] models_dict={models_dict}")
    print(f"[DEBUG load_production_model] bundle exists={_gbp().exists()}")
    return _ModelProxy(_gid(), _gmv(), _gbp(), models_dict)
