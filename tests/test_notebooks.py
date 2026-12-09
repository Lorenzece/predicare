import ast
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import chdir
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from threading import Thread
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SMOKE = __name__ == "__main__" and "--smoke" in sys.argv

def smoke_install_command():
    command = [
        sys.executable, "-m", "pip", "install",
        "-r", str(ROOT / "requirements-notebooks.txt"),
        "-r", str(ROOT / "training/vision/requirements_vision.txt"),
    ]
    if sys.platform == "darwin":
        return command

    try:
        installed = version("torch")
    except PackageNotFoundError:
        installed = ""

    # Garde une variante accélérée compatible déjà installée. Sinon, installe
    # la variante CPU, qui convient aussi à une machine sans carte NVIDIA.
    backend = {"2.11.0+xpu": "xpu", "2.11.0+cu128": "cu128"}.get(installed, "cpu")
    return command + [
        "--extra-index-url", f"https://download.pytorch.org/whl/{backend}",
        f"torch==2.11.0+{backend}", f"torchvision==0.26.0+{backend}",
    ]


if SMOKE:
    subprocess.run(smoke_install_command(), check=True)

import pandas as pd


def notebook_functions(name):
    path = ROOT / "notebooks" / name
    notebook = json.loads(path.read_text(encoding="utf-8"))
    code = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
    scope = {}
    with patch.object(Path, "cwd", return_value=path.parent.parent):
        if "installation-dependances" in code[0]["metadata"].get("tags", []):
            installation = code.pop(0)
            with patch("subprocess.run"):
                exec(compile("".join(installation["source"]), str(path), "exec"), scope)
        exec(compile("".join(code[0]["source"]), str(path), "exec"), scope)
    for cell in code[1:]:
        tree = ast.parse("".join(cell["source"]), filename=str(path))
        functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
        exec(compile(ast.Module(body=functions, type_ignores=[]), str(path), "exec"), scope)
    return scope


class CohortTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.notebook = notebook_functions("01_nettoyage.ipynb")

    def test_reference_reads_backend_then_prefers_local_override(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            raw = root / "data/raw"
            app = root / "backend/app"
            raw.mkdir(parents=True)
            app.mkdir(parents=True)
            record = dict.fromkeys(self.notebook["FEATURES"])
            record.update(uid="INC_1", source_dataset="INCAGI", target=0)
            (app / "reference_patients.json").write_text(json.dumps([record]), encoding="utf-8")
            with patch.dict(self.notebook, ROOT=root, RAW=raw):
                self.assertEqual(self.notebook["historical"]()["target"].tolist(), [0])
                record["target"] = 1
                (raw / "reference_patients.json").write_text(json.dumps([record]), encoding="utf-8")
                self.assertEqual(self.notebook["historical"]()["target"].tolist(), [1])

    def historique_synthetique(self):
        rows = [
            {"uid": f"{name}_{index}", "source_dataset": name, "target": int(index < positives)}
            for name, (count, positives) in (("INCAGI", (60, 10)), ("TRIUNITE", (56, 32)))
            for index in range(count)
        ]
        return pd.DataFrame(rows)

    def test_assemble_checks_reference_counts(self):
        rows = self.historique_synthetique()
        result = self.notebook["assemble"](rows)
        self.assertEqual(len(result), 116)
        self.assertEqual(result.target.sum(), 42)
        with self.assertRaisesRegex(ValueError, "Effectifs"):
            self.notebook["assemble"](rows.iloc[:-1])

    def test_assemble_checks_identifiers_and_binary_targets(self):
        rows = self.historique_synthetique()
        rows.loc[0, "target"] = 2
        with self.assertRaisesRegex(ValueError, "non binaire"):
            self.notebook["assemble"](rows)
        rows.loc[0, "uid"] = rows.loc[1, "uid"]
        with self.assertRaisesRegex(ValueError, "dupliqué"):
            self.notebook["assemble"](rows)


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/":
            payload = self.server.homepage
            content_type = "text/html"
        elif self.path == "/api/health":
            payload = json.dumps({"status": self.server.health_status}).encode()
            content_type = "application/json"
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, format, *args):
        pass


class SiteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.notebook = notebook_functions("05_lancer_site.ipynb")

    def test_preflight_requires_inference_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            app = root / "backend/app"
            app.mkdir(parents=True)
            with patch.dict(self.notebook, ROOT=root), patch.dict(self.notebook, {"compose": lambda *args: None}):
                with self.assertRaisesRegex(FileNotFoundError, "assets.json"):
                    self.notebook["check"]()
                (app / "assets.json").touch()
                with self.assertRaisesRegex(FileNotFoundError, "reference_patients.json"):
                    self.notebook["check"]()
                (app / "reference_patients.json").touch()
                self.notebook["check"]()

    def test_start_runs_compose_only(self):
        calls = []
        with patch.dict(self.notebook, {"compose": lambda *args: calls.append(args)}):
            self.notebook["start"]()
        self.assertEqual(calls, [("up", "--build", "--wait"), ("ps",)])

    def test_http_check_validates_homepage_and_api(self):
        with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
            server.homepage = b'<html><div id="root"></div></html>'
            server.health_status = "ok"
            thread = Thread(target=server.serve_forever)
            thread.start()
            try:
                url = f"http://127.0.0.1:{server.server_port}"
                self.assertEqual(self.notebook["verify"](url), {"status": "ok"})
                server.health_status = "starting"
                with self.assertRaisesRegex(RuntimeError, "ne répond pas correctement"):
                    self.notebook["verify"](url)
                server.homepage = b'<html></html>'
                with self.assertRaisesRegex(RuntimeError, "page GRECCAR"):
                    self.notebook["verify"](url)
            finally:
                server.shutdown()
                thread.join()


def notebook_code(name):
    path = ROOT / "notebooks" / name
    content = json.loads(path.read_text(encoding="utf-8"))
    return {
        cell["id"]: compile("".join(cell["source"]), f"{path}#{cell['id']}", "exec")
        for cell in content["cells"] if cell["cell_type"] == "code"
    }


def run_cells(cells, scope, *ids):
    for identifier in ids or cells:
        exec(cells[identifier], scope)


class ProjectSmokeTests(unittest.TestCase):
    def test_01_02_06_data_and_results(self):
        with tempfile.TemporaryDirectory(prefix="greccar_smoke_donnees_") as directory:
            project = Path(directory)
            (project / "notebooks").mkdir()
            sources = (
                Path("requirements-notebooks.txt"),
                Path("backend/app/reference_patients.json"),
                Path("data/raw/triunite_clinical.xlsx"),
            )
            for source in sources:
                (project / source).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ROOT / source, project / source)
            override = Path("data/raw/reference_patients.json")
            if (ROOT / override).is_file():
                shutil.copyfile(ROOT / override, project / override)
            shutil.copytree(ROOT / "reports" / "reference", project / "reports" / "reference")
            with chdir(project):
                for name in ("01_nettoyage.ipynb", "02_analyse.ipynb", "06_resultats.ipynb"):
                    with self.subTest(notebook=name):
                        tables = []
                        run_cells(notebook_code(name), {"display": tables.append})
                        self.assertTrue(tables)
                        self.assertTrue(all(not table.empty for table in tables))

    def test_03_tabular_training(self):
        cells = notebook_code("03_entrainement.ipynb")
        scope = {}
        with chdir(ROOT):
            run_cells(cells, scope, "installer-dependances", "cell-06", "cell-10")
        np = scope["np"]
        rng = np.random.default_rng(42)
        x = rng.normal(size=(32, 24)).astype(np.float32)
        x[0, 12] = np.nan
        y = np.tile([0, 1], 16)
        x[:, 0] = 2 * y - 1
        cohort = np.tile(["INCAGI", "INCAGI", "TRIUNITE", "TRIUNITE"], 8)
        scope.update(X=x, y=y, cohort=cohort, PRE=list(range(12)), POST=list(range(12, 24)))
        train, test = np.arange(24), np.arange(24, 32)
        for name in ("xgb_predict", "dl_predict"):
            with self.subTest(modele=name):
                scores = scope[name](train, test, 42)
                self.assertEqual(scores.shape, (test.size,))
                self.assertTrue(np.isfinite(scores).all())
                self.assertTrue(((0 <= scores) & (scores <= 1)).all())
                self.assertGreater(float(np.ptp(scores)), 0)

    def test_04_vision_training(self):
        import numpy as np
        from PIL import Image

        cells = notebook_code("04_entrainement_vision.ipynb")
        with tempfile.TemporaryDirectory(prefix="greccar_smoke_vision_") as directory:
            project = Path(directory)
            (project / "notebooks").mkdir()
            (project / "reports").mkdir()
            (project / "notebooks" / "04_entrainement_vision.ipynb").write_bytes(
                (ROOT / "notebooks" / "04_entrainement_vision.ipynb").read_bytes()
            )
            data = project / "data" / "raw" / "dtav"
            data.mkdir(parents=True)
            mask = np.zeros((512, 512), dtype=np.uint8)
            mask[96:416, 96:416] = 1
            mask[208:304, 208:304] = 2
            signal = np.tile(np.arange(512, dtype=np.uint16) % 256, (512, 1)).astype(np.uint8)
            records = []
            for index, split in enumerate(("train", "validation", "test"), start=1):
                image_path = data / f"image_{index}.png"
                label_path = data / f"masque_{index}.png"
                Image.fromarray(np.roll(signal, index * 12, axis=1)).save(image_path)
                Image.fromarray(np.roll(mask, index * 12, axis=1)).save(label_path)
                records.append({
                    "patient_id": f"smoke_{index}", "image_path": str(image_path),
                    "label_path": str(label_path), "split": split,
                })
            frame = pd.DataFrame(records)
            splits = data / "splits_local.csv"
            frame.to_csv(splits, index=False)
            scope = {"ROOT": project, "display": lambda table: self.assertFalse(table.empty)}
            run_cells(cells, scope, "cell-02", "cell-10")
            torch = scope["torch"]
            device = scope["choisir_peripherique"]("auto")
            print(f"Smoke vision : {device.type.upper()}", flush=True)
            if device.type == "cpu":
                torch.set_num_threads(min(4, torch.get_num_threads()))
            scope.update(device=device)
            scope["seed_everything"](scope["SEED"])
            output = project / "reports" / "smoke"
            output.mkdir()
            args = scope["SimpleNamespace"](
                splits=splits, output=output, epochs=1, patience=1, image_size=64,
                batch_size=1, learning_rate=3e-4,
            )
            mean, std = scope["train_statistics"](frame[frame.split == "train"])
            loaders = {}
            for split in ("train", "validation", "test"):
                partition = frame[frame.split == split]
                dataset = scope["DTAVDataset"](partition, args.image_size, mean, std, split == "train")
                loaders[split] = scope["DataLoader"](dataset, batch_size=1, num_workers=0)
            scope.update(
                args=args, loaders=loaders, test_frame=frame[frame.split == "test"],
                mean=mean, std=std,
            )
            run_cells(cells, scope, "initialiser-modele-vision")
            model = scope["model"]
            initial = tuple(parameter.detach().clone() for parameter in model.parameters())
            scope["scaler"] = torch.amp.GradScaler(
                "cuda", init_scale=128.0, enabled=device.type == "cuda",
            )
            run_cells(cells, scope, "cell-14", "cell-16")
            self.assertTrue(
                any(not torch.equal(old, current) for old, current in zip(initial, model.parameters())),
                "Les poids du modèle vision n’ont pas changé pendant l’époque de test.",
            )
            summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["test_n"], 1)
            self.assertEqual(summary["best_epoch"], 1)
            self.assertTrue(np.isfinite(scope["history"][0]["train_loss"]))
            for metric in ("test_dice_rectum_mean", "test_dice_tumour_mean"):
                self.assertTrue(0 <= summary[metric] <= 1)
            self.assertTrue((output / "best_model.pt").is_file())

    def test_05_site_live(self):
        scope = {}
        with chdir(ROOT), patch("webbrowser.open", return_value=True) as open_browser:
            run_cells(notebook_code("05_lancer_site.ipynb"), scope)
        open_browser.assert_called_once_with(scope["DEFAULT_URL"])


def load_tests(loader, tests, pattern):
    suite = unittest.TestSuite()
    classes = (CohortTests, SiteTests, ProjectSmokeTests) if SMOKE else (CohortTests, SiteTests)
    for case in classes:
        suite.addTests(loader.loadTestsFromTestCase(case))
    return suite


if __name__ == "__main__":
    if SMOKE:
        sys.argv.remove("--smoke")
    unittest.main(verbosity=2)
