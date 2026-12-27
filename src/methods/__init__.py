"""Registry of methods. A method has learn(batch) and score(batch); higher score = more anomalous."""
from src.methods.oifor import OIFOR
from src.methods.baselines import asdifor, hst, rrcf, loda

METHODS = {
    "oifor": OIFOR,
    "asdifor": asdifor,
    "hst": hst,
    "rrcf": rrcf,
    "loda": loda,
}
