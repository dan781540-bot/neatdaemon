from __future__ import annotations

import json
import queue
import tempfile
import threading
import time
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from neatdaemon import cli, core


@contextmanager
def patched_history(history: Path):
    with patch.object(core, "HISTORY_FILE", history), patch.object(
        core, "HISTORY_KEY_FILE", history.with_suffix(".key")
    ):
        yield


class CoreHelpersTests(unittest.TestCase):
    def test_ignores_hidden_and_incomplete_files(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            hidden = root / ".secret.txt"
            partial = root / "download.crdownload"
            ordinary = root / "notes.txt"
            for path in (hidden, partial, ordinary):
                path.write_text("data", encoding="utf-8")
            self.assertTrue(core.is_ignorable(hidden))
            self.assertTrue(core.is_ignorable(partial))
            self.assertFalse(core.is_ignorable(ordinary))
            self.assertTrue(core.is_ignorable(root / "missing.txt"))

    def test_wait_until_ready_requires_stability(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "ready.txt"
            path.write_text("finished", encoding="utf-8")
            self.assertTrue(core.wait_until_ready(path, timeout=0.5, stable_for=0.06, poll_interval=0.01))

    def test_wait_until_ready_rejects_file_that_keeps_changing(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "slow.txt"
            path.write_text("0", encoding="utf-8")

            def keep_writing() -> None:
                for index in range(1, 8):
                    time.sleep(0.025)
                    path.write_text(str(index), encoding="utf-8")

            writer = threading.Thread(target=keep_writing)
            writer.start()
            result = core.wait_until_ready(path, timeout=0.11, stable_for=0.09, poll_interval=0.01)
            writer.join()
            self.assertFalse(result)

    def test_wait_until_ready_rejects_invalid_timeouts(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaises(ValueError):
                core.wait_until_ready(Path(temporary), timeout=0)

    def test_sanitizes_model_proposed_names_and_paths(self) -> None:
        self.assertEqual(core._sanitize_name("../../Bad name?.PDF", ".PDF"), "Bad_name.pdf")
        folder = core._sanitize_folder("../../Finance\\Receipts")
        self.assertEqual(folder.as_posix(), "Finance/Receipts")
        self.assertLessEqual(len(folder.parts), 2)

    def test_unique_path_counts_dangling_symlink_as_occupied(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dangling_link = root / "name.txt"
            dangling_link.symlink_to(root / "missing-target")
            self.assertEqual(core._unique_path(dangling_link), root / "name_1.txt")

    def test_json_parser_accepts_fence_but_requires_object(self) -> None:
        self.assertEqual(core._extract_json('```json\n{"folder":"Docs"}\n```'), {"folder": "Docs"})
        with self.assertRaises(ValueError):
            core._extract_json('["not", "an", "object"]')

    def test_remote_endpoint_requires_explicit_opt_in(self) -> None:
        core._require_local_endpoint("http://localhost:11434/v1", allow_remote=False)
        core._require_local_endpoint("http://127.0.0.1:11434/v1", allow_remote=False)
        with self.assertRaisesRegex(ValueError, "--allow-remote"):
            core._require_local_endpoint("https://api.example.test/v1", allow_remote=False)
        core._require_local_endpoint("https://api.example.test/v1", allow_remote=True)

    def test_text_reading_is_bounded(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "large.txt"
            path.write_text("x" * (core.MAX_TEXT_BYTES * 2), encoding="utf-8")
            self.assertLessEqual(len(core._read_text_snippet(path, limit=100)), 100)

    def test_large_pdf_is_not_parsed(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "large.pdf"
            path.write_bytes(b"x" * 8)
            with patch.object(core, "MAX_PDF_BYTES", 4), patch.object(core, "PdfReader") as reader:
                self.assertEqual(core._read_text_snippet(path), "")
                reader.assert_not_called()

    def test_symlinked_files_are_ignored(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            target = root / "target.txt"
            link = root / "linked.txt"
            target.write_text("secret", encoding="utf-8")
            link.symlink_to(target)
            self.assertTrue(core.is_ignorable(link))


class FileMoveTests(unittest.TestCase):
    def test_dry_run_does_not_move_or_write_history(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "Downloads" / "original.txt"
            destination = root / "Documents" / "Notes" / "renamed.txt"
            source.parent.mkdir(parents=True)
            source.write_text("keep", encoding="utf-8")
            plan = core.OrganizationPlan(source, destination, "Notes", destination.name, "test", root / "Documents")
            with patched_history(root / "history.jsonl"):
                self.assertEqual(core.apply_plan(plan, dry_run=True), destination)
                self.assertTrue(source.exists())
                self.assertFalse((root / "history.jsonl").exists())

    def test_apply_and_undo_restore_original_file(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "Downloads" / "original.txt"
            destination = root / "Documents" / "Notes" / "renamed.txt"
            source.parent.mkdir(parents=True)
            source.write_text("keep", encoding="utf-8")
            plan = core.OrganizationPlan(source, destination, "Notes", destination.name, "test", root / "Documents")
            history = root / "history.jsonl"
            with patched_history(history):
                moved = core.apply_plan(plan)
                self.assertFalse(source.exists())
                self.assertEqual(moved.read_text(encoding="utf-8"), "keep")
                self.assertEqual(len(history.read_text(encoding="utf-8").splitlines()), 1)
                restored = core.undo_last()
                self.assertEqual(restored, [(moved, source)])
                self.assertEqual(source.read_text(encoding="utf-8"), "keep")
                self.assertEqual(history.read_text(encoding="utf-8"), "")

    def test_apply_uses_numbered_name_instead_of_overwriting(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "Downloads" / "original.txt"
            destination = root / "Documents" / "Notes" / "renamed.txt"
            source.parent.mkdir(parents=True)
            destination.parent.mkdir(parents=True)
            source.write_text("new", encoding="utf-8")
            destination.write_text("existing", encoding="utf-8")
            plan = core.OrganizationPlan(source, destination, "Notes", destination.name, "test", root / "Documents")
            with patched_history(root / "history.jsonl"):
                moved = core.apply_plan(plan)
            self.assertEqual(moved.name, "renamed_1.txt")
            self.assertEqual(destination.read_text(encoding="utf-8"), "existing")
            self.assertEqual(moved.read_text(encoding="utf-8"), "new")

    def test_apply_rejects_destination_symlink_escape(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            downloads = root / "Downloads"
            destination_root = root / "Documents"
            outside = root / "outside"
            downloads.mkdir()
            destination_root.mkdir()
            outside.mkdir()
            source = downloads / "original.txt"
            source.write_text("keep", encoding="utf-8")
            (destination_root / "Escape").symlink_to(outside, target_is_directory=True)
            plan = core.OrganizationPlan(
                source,
                destination_root / "Escape" / "renamed.txt",
                "Escape",
                "renamed.txt",
                "test",
                destination_root,
            )
            with self.assertRaisesRegex(ValueError, "outside"):
                core.apply_plan(plan)
            self.assertTrue(source.exists())
            self.assertFalse((outside / "renamed.txt").exists())

    def test_undo_uses_numbered_name_if_original_exists(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            original = root / "Downloads" / "item.txt"
            moved = root / "Documents" / "item.txt"
            original.parent.mkdir()
            moved.parent.mkdir()
            original.write_text("new original", encoding="utf-8")
            moved.write_text("moved content", encoding="utf-8")
            history = root / "history.jsonl"
            with patched_history(history):
                key = core._history_key(create=True)
                record = core._signed_history_record({"from": str(original), "to": str(moved)}, key)
                history.write_text(json.dumps(record) + "\n", encoding="utf-8")
                restored = core.undo_last()
            self.assertEqual(restored[0][1].name, "item_1.txt")
            self.assertEqual(original.read_text(encoding="utf-8"), "new original")
            self.assertEqual(restored[0][1].read_text(encoding="utf-8"), "moved content")

    def test_missing_moved_file_keeps_history_entry(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            history = root / "history.jsonl"
            moved = root / "gone.txt"
            original = root / "original.txt"
            entry = {"from": str(original), "to": str(moved)}
            with patched_history(history):
                key = core._history_key(create=True)
                signed_entry = core._signed_history_record(entry, key)
                history.write_text(json.dumps(signed_entry) + "\n", encoding="utf-8")
                self.assertEqual(core.undo_last(), [])
            self.assertTrue(history.exists())
            self.assertEqual(json.loads(history.read_text(encoding="utf-8")), signed_entry)

    def test_corrupt_history_is_reported_without_rewriting(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            history = Path(temporary) / "history.jsonl"
            history.write_text("{broken\n", encoding="utf-8")
            with patched_history(history):
                with self.assertRaisesRegex(ValueError, "line 1"):
                    core.undo_last()
            self.assertEqual(history.read_text(encoding="utf-8"), "{broken\n")

    def test_undo_rejects_non_positive_count(self) -> None:
        with self.assertRaises(ValueError):
            core.undo_last(0)

    def test_undo_rejects_tampered_path_without_moving_it(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "Downloads" / "source.txt"
            moved = root / "Documents" / "organized.txt"
            unrelated = root / "private.txt"
            source.parent.mkdir()
            source.write_text("ordinary file", encoding="utf-8")
            unrelated.write_text("do not move", encoding="utf-8")
            plan = core.OrganizationPlan(source, moved, "Documents", moved.name, "test", root / "Documents")
            history = root / "history.jsonl"
            with patched_history(history):
                core.apply_plan(plan)
                record = json.loads(history.read_text(encoding="utf-8"))
                record["to"] = str(unrelated)
                history.write_text(json.dumps(record) + "\n", encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "integrity"):
                    core.undo_last()
            self.assertTrue(unrelated.exists())
            self.assertEqual(unrelated.read_text(encoding="utf-8"), "do not move")


class WatchQueueTests(unittest.TestCase):
    def test_full_queue_applies_backpressure_instead_of_dropping_event(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "incoming.txt"
            path.write_text("ready", encoding="utf-8")
            work_queue: queue.Queue[object] = queue.Queue(maxsize=1)
            work_queue.put("already queued")
            handler = cli._DownloadHandler(work_queue)
            producer = threading.Thread(target=handler._enqueue, args=(str(path),))
            producer.start()
            time.sleep(0.03)
            self.assertTrue(producer.is_alive())
            self.assertEqual(work_queue.get_nowait(), "already queued")
            work_queue.task_done()
            producer.join(timeout=1)
            self.assertFalse(producer.is_alive())
            self.assertEqual(work_queue.get_nowait(), path)
            work_queue.task_done()


if __name__ == "__main__":
    unittest.main()
