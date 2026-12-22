"""crit serve --engine ENGINE: an engine of routes (crit engine, crit pull), each route served as a run's sealed
candidate is. Where an engine is and what a route loads are crit.engine's (EngineStore.open, Engine.serving); this
module adds what the server needs on top."""
from crit.run.store import ROOT

from .engine import EngineError, ServedEngine, package_capabilities, package_signature


def route_spec(engine, model, verify_model=False):
    """What crit serve loads for one route of an engine of routes (crit.engine.routes.Engine): Engine.serving and
    what Core says the materialised package serves, in the form a run's sealed candidate takes."""
    served = engine.serving(model)
    package = str(served["package"])
    return dict(run_id="engine", candidate_id=model, selector=model, package_sha256=served["route"]["digest"],
                package_path=package, model_path=served["model_path"], model_manifest=served["model_manifest"],
                configuration=served["configuration"], limits=served["limits"], drafters=served["drafters"],
                label=served["label"],
                capabilities=package_capabilities(package, served["model_path"], served["configuration"]),
                signature=package_signature(served["package"]), verify_model=verify_model)


def engine_of(name, store, gpu=None, **options):
    """crit serve --engine NAME: the engine NAME names in the store (or a folder), served by its route table on `gpu`
    (this machine's GPU, or None)."""
    from crit.engine.store import EngineStore
    return RoutedEngine(EngineStore(store).open(name), reference=name, gpu=gpu, **options)


def machine_gpu(project):
    """This machine's GPU from settings.toml's device (a crit eval probe result), or None when it names none."""
    from crit.engine.routes import gpu_of
    from crit.settings import device_probe, probe_file
    path = probe_file(project)
    return gpu_of(device_probe(project, path)) if path is not None and path.is_file() else None


class RoutedEngine(ServedEngine):
    """An engine of routes (crit engine, crit pull) behind the API: its model catalog is its route table. The request's
    model names a route; none, or the engine's own name, is the default route. An engine of one route serves it under
    any name, as an installed engine always has; with several, a model that has no route is refused with a 404 that
    names how to build one (crit run create --onto ENGINE), never served by another route or by library defaults. A
    model with several routes (fast, exact, long) is asked for as MODEL:NAME, or through a catalog alias. `gpu` is the
    GPU this server runs on (settings.toml's device): a route is served in its version for that GPU (the route, or
    its port MODEL[:NAME]#GPU), and one without a version for it is refused, naming crit engine port."""
    def __init__(self, folder, *, reference=None, route=None, gpu=None, project=ROOT, **options):
        from crit.engine.routes import Engine
        self.engine = folder if isinstance(folder, Engine) else Engine(folder)
        self.reference = reference or str(self.engine.folder)   # how the user named it: OWNER/NAME or its folder
        self.gpu = gpu
        if not self.engine.route_keys():
            raise ValueError(f"{self.engine.name} has no route to serve; crit engine add adds one")
        if route is not None and "#" in route and route in self.engine.record["routes"]:
            super().__init__(None, "engine", route, project=project, **options)   # a GPU's version, named
            return
        if route is not None and route not in self.bases():
            raise ValueError(self.no_route(route))
        # The route served when a request names none: `route` (crit bench measures one), else the engine's default,
        # else the first route this GPU has a version of.
        served = self.served()
        wanted = route or self._base(self.engine.record["default"])
        if wanted not in served:
            if route is not None or not served:
                self.engine.resolve(wanted, gpu)   # raises, naming crit engine port
            wanted = next(iter(served))
        super().__init__(None, "engine", served[wanted], project=project, **options)

    @staticmethod
    def _base(key):
        from crit.engine.routes import base_key
        return base_key(key)

    def bases(self):
        """The routes as clients name them (MODEL or MODEL:NAME), the default first."""
        return list(dict.fromkeys(self._base(key) for key in self.engine.route_keys()))

    def served(self):
        """{route as clients name it: the route key that serves it on this GPU}, for the routes this GPU has."""
        found = {}
        for base in self.bases():
            try:
                found[base] = self.engine.resolve(base, self.gpu)
            except ValueError:
                continue
        return found

    def selected(self):
        return self.requested_candidate

    def _verify(self, candidate_id, **_):
        if candidate_id not in self.engine.record["routes"]:
            raise EngineError(self.no_route(candidate_id), 404)
        return route_spec(self.engine, candidate_id, self.verify_model)

    def no_route(self, model):
        return (f"{self.engine.name} has no route for {model} (routes: {', '.join(self.bases())}); build one "
                f"with crit run create --onto {self.reference}, then crit engine add {self.reference} --run RUN")

    def candidates(self, refresh=False):
        """Every route this GPU has, labelled from its record: a route whose checkpoint is gone stays listed and fails
        when asked, and never keeps the others from serving."""
        return [{"candidate_id": key, "label": self.engine.label(key)} for key in self.served().values()]

    def model_id(self, candidate_id=None):
        if len(self.bases()) == 1:
            return self.engine.name
        return self._base(candidate_id or self.default)

    def resolve_model(self, model):
        """The route a request's model names, in its version for this GPU: none, or the engine's own name, is the
        default route; MODEL:NAME is that route; MODEL is its unnamed route, else its only one. An engine of one route
        serves it under any name; any other name, or a model whose routes are all named, is a 404 that lists the
        routes, and a route this GPU has no version of a 404 that names crit engine port."""
        from crit.engine.routes import ROUTE_ID
        bases = self.bases()
        if model is None or model == self.engine.name:
            return self.default
        if model in self.engine.record["routes"] and "#" in model:
            return model
        if model in bases:
            wanted = model
        elif len(bases) == 1:
            return self.default
        else:
            named = self.engine.routes_of(model) if ROUTE_ID.fullmatch(model) else []
            if len(named) > 1:
                raise EngineError(f"{self.engine.name} has several routes for {model} ({', '.join(named)}): name one "
                                  "as MODEL:NAME", 404)
            if not named:
                raise EngineError(self.no_route(model), 404)
            wanted = named[0]
        try:
            return self.engine.resolve(wanted, self.gpu)
        except ValueError as exc:
            raise EngineError(str(exc), 404) from None
