"""Static regression check for missing module-level imports, without CUDA."""
import builtins
from pathlib import Path
import symtable
import unittest


class StaticNames(unittest.TestCase):
    def test_phase_c_modules(self):
        for path in sorted(Path(__file__).parent.glob("*.py")):
            with self.subTest(module=path.name):
                source = path.read_text()
                compile(source, str(path), "exec")
                table = symtable.symtable(source, str(path), "exec")
                known = set(dir(builtins)) | {"__file__", "__name__", "__package__"}
                known.update(x.get_name() for x in table.get_symbols()
                             if x.is_assigned() or x.is_imported() or x.is_namespace())

                def walk(scope):
                    for symbol in scope.get_symbols():
                        if symbol.is_global() and symbol.is_referenced():
                            self.assertIn(symbol.get_name(), known,
                                          f"{path.name}:{scope.get_name()}")
                    for child in scope.get_children():
                        walk(child)

                walk(table)


if __name__ == "__main__":
    unittest.main()
