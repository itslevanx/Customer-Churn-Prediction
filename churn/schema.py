"""Contrato de datos para entrenamiento y predicción."""
from __future__ import annotations
import math

FIELDS = {
    'tenure_months': {'label': 'Antigüedad (meses)', 'kind': 'integer', 'min': 1, 'max': 84, 'default': 14},
    'monthly_fee': {'label': 'Cuota mensual (S/)', 'kind': 'number', 'min': 20, 'max': 250, 'default': 119.9},
    'support_tickets': {'label': 'Consultas a soporte (90 días)', 'kind': 'integer', 'min': 0, 'max': 12, 'default': 3},
    'late_payments': {'label': 'Pagos atrasados (6 meses)', 'kind': 'integer', 'min': 0, 'max': 6, 'default': 2},
    'outage_hours': {'label': 'Interrupciones (horas / 90 días)', 'kind': 'number', 'min': 0, 'max': 120, 'default': 11},
    'usage_change': {'label': 'Variación de uso (%, 30 días)', 'kind': 'number', 'min': -80, 'max': 80, 'default': -20},
    'contract': {'label': 'Tipo de contrato', 'kind': 'category', 'choices': {'monthly': 'Mensual', 'annual': 'Anual', 'biennial': 'Bianual'}, 'default': 'monthly'},
    'autopay': {'label': 'Pago automático', 'kind': 'category', 'choices': {'yes': 'Sí', 'no': 'No'}, 'default': 'no'},
    'service': {'label': 'Tipo de conexión', 'kind': 'category', 'choices': {'fiber': 'Fibra óptica', 'cable': 'Cable', 'wireless': 'Inalámbrica'}, 'default': 'fiber'},
}
NUMERIC = [k for k, v in FIELDS.items() if v['kind'] != 'category']
CATEGORICAL = [k for k, v in FIELDS.items() if v['kind'] == 'category']
FEATURES = list(FIELDS)
TARGET = 'churn_next_30d'


def validate(payload: object) -> dict:
    if not isinstance(payload, dict) or set(payload) != set(FIELDS):
        raise ValueError('El perfil debe contener exactamente las variables del formulario.')
    validated = {}
    for key, spec in FIELDS.items():
        value = payload[key]
        if spec['kind'] == 'category':
            if not isinstance(value, str) or value not in spec['choices']:
                raise ValueError(f"Categoría inválida: {spec['label']}.")
        else:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"Valor numérico requerido: {spec['label']}.")
            if not spec['min'] <= value <= spec['max'] or not math.isfinite(value):
                raise ValueError(f"Valor fuera del rango: {spec['label']}.")
            if spec['kind'] == 'integer' and int(value) != value:
                raise ValueError(f"Se requiere un entero: {spec['label']}.")
            value = int(value) if spec['kind'] == 'integer' else float(value)
        validated[key] = value
    return validated
