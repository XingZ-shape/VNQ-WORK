import subprocess
import sys
import textwrap
import unittest


class PoseidonImportIsolationTests(unittest.TestCase):
    def test_poseidon_experiment_import_does_not_load_parent_experiment(self):
        code = textwrap.dedent(
            """
            import builtins
            import importlib

            orig_import = builtins.__import__

            def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
                if name == "pcjc_exp.experiment" or (name == "experiment" and level == 2):
                    raise AssertionError("Poseidon import must not load pcjc_exp.experiment")
                return orig_import(name, globals, locals, fromlist, level)

            builtins.__import__ = guarded_import
            mod = importlib.import_module("pcjc_exp.poseidon_l.experiment")
            assert hasattr(mod, "run_poseidon_l_experiment")
            """
        )
        result = subprocess.run([sys.executable, "-c", code], text=True, capture_output=True)
        self.assertEqual(result.returncode, 0, msg=result.stderr + result.stdout)


if __name__ == "__main__":
    unittest.main()
