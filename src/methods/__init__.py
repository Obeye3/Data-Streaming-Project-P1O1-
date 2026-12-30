"""Registry of methods. A method has learn(batch) and score(batch); higher score = more anomalous."""
from src.methods.oifor import OIFOR
from src.methods.baselines import asdifor, hst, rrcf, loda
from src.methods.multires_oifor import MultiResolutionOIFOR

METHODS = {
    "oifor": OIFOR,
    "multires_oifor": MultiResolutionOIFOR,
    "asdifor": asdifor,
    "hst": hst,
    "rrcf": rrcf,
    "loda": loda,
}
