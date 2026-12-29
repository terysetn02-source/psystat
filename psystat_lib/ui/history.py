"""Undo and redo."""


class HistoryMixin:
    def _snapshot(self):
        """The dataset together with its labels and scales, so that undo restores both."""
        return (self.df.copy(), dict(self.var_labels), dict(self.var_value_labels), dict(self.var_scales))

    def _restore_snapshot(self, snap):
        self.df, labels, value_labels, scales = snap
        self.var_labels, self.var_value_labels, self.var_scales = dict(labels), dict(value_labels), dict(scales)

    def save_state(self):
        """Call BEFORE changing the data: makes the change undoable."""
        if self.df is not None:
            self._push_history(self._snapshot())

    def _push_history(self, snap):
        self.history.append(snap)
        # Each entry is a full copy of the data: keep the total below about 256 MB.
        entry_mb = snap[0].memory_usage(deep=True).sum() / (1024 * 1024)
        while len(self.history) > 1 and entry_mb * len(self.history) > 256:
            self.history.pop(0)
            if not getattr(self, '_undo_mem_warned', False):
                self._undo_mem_warned = True
                self.statusBar().showMessage(
                    f"⚠ Undo history trimmed: dataset is large (~{entry_mb:.0f} MB/copy). "
                    "Only the most recent undo step(s) are kept to protect available memory.", 8000)
        if len(self.history) > self.MAX_UNDO_HISTORY:
            self.history.pop(0)
        self.redo_stack.clear()
        self._sync_history_controls()
        self._mark_dirty()

    def _rollback_state(self):
        """Take back a save_state() whose operation failed or was cancelled. Unlike undo, this leaves no Redo step."""
        if self.history:
            self._restore_snapshot(self.history.pop())
        self._sync_history_controls()

    def _sync_history_controls(self):
        self.undo_action.setEnabled(bool(self.history))
        self.redo_action.setEnabled(bool(self.redo_stack))
        self._sync_dm_undo_btns()

    def undo_data(self):
        self._step_history(self.history, self.redo_stack)

    def redo_data(self):
        self._step_history(self.redo_stack, self.history)

    def _step_history(self, source, target):
        if not source:
            return
        target.append(self._snapshot())
        if len(target) > self.MAX_UNDO_HISTORY:
            target.pop(0)
        self._restore_snapshot(source.pop())
        self._mark_dirty()
        self.update_global_dropdowns()
        self.populate_data_tables()
        self._sync_history_controls()

    def _dm_undo(self):
        """Undo button in the Data Management panel — delegates to undo_data()
        and syncs the panel button states."""
        self.undo_data()
        self._sync_dm_undo_btns()

    def _dm_redo(self):
        """Redo button in the Data Management panel — delegates to redo_data()
        and syncs the panel button states."""
        self.redo_data()
        self._sync_dm_undo_btns()

    def _sync_dm_undo_btns(self):
        """Keep the Data Management undo/redo panel buttons in sync with
        the Edit-menu actions (both represent the same history stack)."""
        if hasattr(self, 'dm_undo_btn'):
            self.dm_undo_btn.setEnabled(bool(self.history))
            can_undo = bool(self.history)
            self.dm_undo_btn.setToolTip(
                f"Undo the last data change — {len(self.history)} step(s) available (Ctrl+Z)"
                if can_undo else "Nothing to undo"
            )
        if hasattr(self, 'dm_redo_btn'):
            self.dm_redo_btn.setEnabled(bool(self.redo_stack))
            can_redo = bool(self.redo_stack)
            self.dm_redo_btn.setToolTip(
                f"Redo — {len(self.redo_stack)} step(s) available (Ctrl+Y)"
                if can_redo else "Nothing to redo"
            )
