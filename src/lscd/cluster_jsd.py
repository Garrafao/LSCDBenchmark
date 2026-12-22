import scipy
from tqdm import tqdm
import logging
from pydantic import Field

from src import wsi
from src.lscd.model import GradedLSCDModel
from src.lemma import Lemma, UsePairOptions

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ClusterJSD(GradedLSCDModel):
    wsi: wsi.WSIModel
    use_pair_options: UsePairOptions = Field(alias="use_pairs")

    def predict(self, lemma: Lemma) -> float:
        logger.info(f"[ClusterJSD] lemma: {lemma.name}")
        logger.info(f"[ClusterJSD] Starting prediction for lemma: ")
        uses = lemma.get_uses()
        use_pairs = lemma.use_pairs(
            group=self.use_pair_options.group, 
            sample=self.use_pair_options.sample # sampling here will override sampling and predict_all, more of efficiency problem
        )
        logger.info(f"[ClusterJSD] Got {len(use_pairs)} use pairs")

        logger.info("[ClusterJSD] Clustering...")
        clusters = dict(zip([use.identifier for use in uses], self.wsi.predict_all(uses, use_pairs)))
        logger.info("[ClusterJSD] Making sense frequency distributions...")
        c1, c2 = self.wsi.make_freq_dists(
            clusters, lemma.useid_to_grouping(), lemma.groupings
        )
        print(c1, c2)
        logger.info("[ClusterJSD] Measuring change...")
        return scipy.spatial.distance.jensenshannon(c1, c2, base=2.0)  # type: ignore

    def predict_all(self, lemmas: list[Lemma]) -> list[float]:
        return [self.predict(lemma) for lemma in lemmas]