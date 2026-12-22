import scipy
import numpy as np
from tqdm import tqdm
import logging
from pydantic import Field

from src import wsi
from src.lscd.model import BinaryLSCDModel
from src.lemma import Lemma, UsePairOptions

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ClusterBinary(BinaryLSCDModel):
    wsi: wsi.WSIModel
    k: int
    n: int
    use_pair_options: UsePairOptions = Field(alias="use_pairs")

    def predict(self, lemma: Lemma) -> float:
        logger.info(f"[ClusterBinary] lemma: {lemma.name}")
        logger.info(f"[ClusterBinary] Starting prediction for lemma: ")
        uses = lemma.get_uses()
        use_pairs = lemma.use_pairs(
            group=self.use_pair_options.group, 
            sample=self.use_pair_options.sample # sampling here will override sampling and predict_all, more of efficiency problem
        )
        logger.info(f"[ClusterBinary] Got {len(use_pairs)} use pairs")

        logger.info("[ClusterBinary] Clustering...")
        clusters = dict(zip([use.identifier for use in uses], self.wsi.predict(uses, use_pairs)))
        logger.info("[ClusterBinary] Making sense frequency distributions...")
        c1, c2 = self.wsi.make_freq_dists(
            clusters, lemma.useid_to_grouping(), lemma.groupings
        )
        print(c1, c2)
        logger.info("[ClusterBinary] Measuring change...")
        gain = int(np.sum([1 for (f1,f2) in zip(c1, c2) if f1<=self.k and f2>=self.n])) # get gained clusters 
        loss = int(np.sum([1 for (f1,f2) in zip(c1, c2) if f2<=self.k and f1>=self.n])) # get lost clusters 
        B = 1 if gain > 0 or loss > 0 else 0 # get binary change as gain or loss
        print(B)

        return B

    def predict_all(self, lemmas: list[Lemma]) -> list[float]:
        return [self.predict(lemma) for lemma in lemmas]