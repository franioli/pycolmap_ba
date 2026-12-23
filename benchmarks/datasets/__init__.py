"""The scenes of every dataset. A new dataset is one more module with its `SCENES`."""

from datasets import enrich, eth3d

SCENES = {scene.name: scene for scene in (*enrich.SCENES, *eth3d.SCENES)}
