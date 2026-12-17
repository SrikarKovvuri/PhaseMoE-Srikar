"""Install before graph capture. All classes keep the automatic SM90 packing."""
import json
import os
from functools import partial
from pathlib import Path

from qwen35_validation.integrations import bridge
from t8_serving import hook


class Worker:
    def init_worker_extension(self):
        self._parity_arm=os.environ["T8_ARM"]
        if self._parity_arm=="A":
            return bridge.Worker.init_worker_extension(self)
        if self._parity_arm=="Y":
            from t8_serving import packed
            from t8_parity.fused import execute
            selection=json.loads(Path(__file__).with_name("selection.json").read_text())
            self._parity_cfg=tuple(selection["config"])
            # Same eligibility rules, worker-local application and post-capture
            # checks as X. Only the selected implementation changes.
            packed.execute=partial(execute,config=self._parity_cfg)
        elif self._parity_arm!="X":
            raise RuntimeError("No candidate selected")
        hook.Worker.init_worker_extension(self)

    def phasemoe_status(self):
        if self._parity_arm=="A":
            return bridge.Worker.phasemoe_status(self)
        result=hook.Worker.phasemoe_status(self)
        if self._parity_arm=="Y":
            result.update(variant="fused",frozen=self._parity_cfg)
        return result

    def phasemoe_mark(self,tag,capture=None):
        if self._parity_arm=="A":
            return bridge.Worker.phasemoe_mark(self,tag,capture)
        return hook.Worker.phasemoe_mark(self,tag,capture)

