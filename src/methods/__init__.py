"""Registry of methods. A method has learn(batch) and score(batch); higher score = more anomalous."""
from src.methods.oifor import OIFOR

METHODS = {
    "oifor": OIFOR,
}
