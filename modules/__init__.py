"""Public detector components, loaded on demand."""
from importlib import import_module

_MODULES = {'Enhanced2A2SDetector': 'enhanced_detector',
            'CentroidTracker': 'centroid_tracker',
            'LineCounter': 'line_counter',
            'PostureClassifier': 'posture_classifier',
            'FaceProcessor': 'face_processor',
            'ZoneAnalyzer': 'zone_analyzer',
            'IDRelinker': 'zone_analyzer',
            'AlertSystem': 'alert_system',
            'StructuredAlertLogger': 'alert_system',
            'PPEDetector': 'ppe_detector',
            'RiskScorer': 'risk_scorer',
            'SafeGuardConfig': 'config_loader',
            'get_config': 'config_loader'}
__all__ = list(_MODULES)

def __getattr__(name):
    if name not in _MODULES:
        raise AttributeError(name)
    value = getattr(import_module("." + _MODULES[name], __name__), name)
    globals()[name] = value
    return value
