"""CLASS for Cobaya, repeated with a more relaxed recombination tolerance when the solver fails (same ladder as pbhrecast_v7.run_class)."""
from cobaya.theories.classy import classy


class PBHClassy(classy):
    tolerances = (1e-5, 3e-5, 1e-4)

    @classmethod
    def get_defaults(cls, *a, **k):
        d = classy.get_defaults(*a, **k); return d

    def calculate(self, state, want_derived=True, **params):
        for tol in self.tolerances:
            self.extra_args["tol_thermo_integration"] = tol
            if super().calculate(state, want_derived, **params) is not False:
                return True
        return False
