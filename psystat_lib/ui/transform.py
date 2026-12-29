"""Data Management: computing, recoding and selecting cases."""
import numpy as np
import pandas as pd
from PyQt6.QtWidgets import QMessageBox

from psystat_lib import files as pio


class TransformMixin:
    def duplicate_variable(self):
        if self.df is None: return
        orig_col = self.dup_var_combo.currentText()
        new_col = self.dup_new_name.text().strip()
        
        if not orig_col or not new_col: 
            return QMessageBox.warning(self, "Warning", "Please select a variable and provide a new name.")
            
        if new_col in self.df.columns:
            return QMessageBox.warning(self, "Warning", "A variable with this new name already exists.")
            
        try:
            self.save_state()
            # Force conversion to numeric (non-string). Invalid text will be cleanly converted to NaN.
            self.df[new_col] = pd.to_numeric(self.df[orig_col], errors='coerce')
            
            # Carry over labels
            self.var_labels[new_col] = self.var_labels.get(orig_col, "") + " (Copy)"
            self.var_value_labels[new_col] = self.var_value_labels.get(orig_col, "")
            self.var_scales[new_col] = "Interval" if self.df[new_col].nunique() > 5 else "Nominal"
            
            self.update_global_dropdowns()
            self.populate_data_tables()
            QMessageBox.information(self, "Success", f"Variable '{orig_col}' was duplicated as '{new_col}' (numeric)."
                                    + self._lost_values_note(self.df[orig_col], self.df[new_col]))
        except Exception as e:
            self._rollback_state()
            QMessageBox.critical(self, "Error", f"Could not duplicate variable: {str(e)}")

            
    def run_recode(self):
        if self.df is None: return  # FIX: guard against running without data loaded
        var = self.recode_var_combo.currentText()
        rules_raw = self.recode_rules.text().strip()
        
        if not var or not rules_raw: return
        
        try:
            self.save_state()
            target_col = var
            if self.recode_new_var_chk.isChecked():
                target_col = self.recode_new_name.text().strip()
                if not target_col: 
                    self._rollback_state()
                    return QMessageBox.warning(self, "Warning", "Please provide a name for the new recoded variable.")

            # Parse bulk mapping rules
            rules = [r.strip() for r in rules_raw.split(',') if r.strip()]
            mapping = {}
            for r in rules:
                if '=' not in r:
                    self._rollback_state()
                    return QMessageBox.warning(self, "Warning", f"Invalid rule format: '{r}'. Please use Old=New format (e.g., Male=1, Female=2).")
                old_v, new_v = r.split('=', 1)
                mapping[old_v.strip().strip("'\"")] = new_v.strip().strip("'\"")

            # Safely create the target column if it doesn't exist
            if target_col not in self.df.columns:
                self.df[target_col] = self.df[var].copy()
                
            # Drop categorical restrictions immediately by converting to object
            self.df[target_col] = self.df[target_col].astype(object)
            
            replaced_total = 0
            
            for old_clean, new_clean in mapping.items():
                is_nan_old = old_clean.lower() in ['nan', 'none', 'null', 'na', '']
                is_nan_new = new_clean.lower() in ['nan', 'none', 'null', 'na', '']

                if is_nan_new:
                    new_val = np.nan
                else:
                    try:
                        new_val = float(new_clean) if '.' in new_clean else int(new_clean)
                    except ValueError:
                        new_val = new_clean

                # Vectorized Mask Matching (Highly Robust)
                if is_nan_old:
                    mask = self.df[var].isna()
                else:
                    # Match strings robustly (ignores leading/trailing spaces and case)
                    mask = self.df[var].astype(str).str.strip().str.lower() == old_clean.lower()
                    
                    # Add numeric equivalency if applicable
                    try:
                        num_old = float(old_clean)
                        mask_num = pd.to_numeric(self.df[var], errors='coerce') == num_old
                        mask = mask | mask_num
                    except ValueError:
                        pass

                replaced_count = mask.sum()
                replaced_total += replaced_count
                
                # Apply the new value directly via the mask
                self.df.loc[mask, target_col] = new_val

            if replaced_total == 0:
                self._rollback_state()
                return QMessageBox.warning(self, "No Matches Found", f"Could not find any values matching your rules in '{var}'. Check for typos.")

            # Core Fix: Explicit user control to force numeric conversion
            recoded = self.df[target_col]
            if self.recode_force_num.isChecked():
                self.df[target_col] = pd.to_numeric(self.df[target_col], errors='coerce')
            else:
                try:
                    self.df[target_col] = pd.to_numeric(self.df[target_col])
                except (ValueError, TypeError):
                    pass                         # text labels stay text

            if target_col not in self.var_labels:
                self.var_labels[target_col] = self.var_labels.get(var, "")
                self.var_value_labels[target_col] = self.var_value_labels.get(var, "")

            self.update_global_dropdowns()
            self.populate_data_tables()
            QMessageBox.information(self, "Success", f"Successfully recoded {replaced_total} instance(s) in {target_col}."
                                    + self._lost_values_note(recoded, self.df[target_col]))
        except Exception as e:
            self._rollback_state()
            QMessageBox.critical(self, "Error", f"Recoding Failed: {str(e)}")

    def apply_value_labels(self):
        """New text variable holding the value label of each code; codes without a label stay as they are."""
        var = self.recode_var_combo.currentText()
        if self.df is None or not var: return
        labels = pio.recode_labels(self.var_value_labels.get(var, ""))
        if not labels:
            return QMessageBox.warning(self, "No Value Labels",
                f"'{var}' has no value labels. Add them under Variable Info, for example: 1=Female, 2=Male")
        new = f"{var}_label"
        if new in self.df.columns:
            return QMessageBox.warning(self, "Name Exists", f"A variable named '{new}' already exists.")
        self.save_state()
        self.df[new] = [np.nan if pio.is_missing(v) else labels.get(pio.cell_text(v), pio.cell_text(v)) for v in self.df[var]]
        self.var_labels[new] = self.var_labels.get(var, "")
        self.var_value_labels[new] = ""
        self.var_scales[new] = self.var_scales.get(var, "Nominal")
        self.update_global_dropdowns()
        self.populate_data_tables()
        QMessageBox.information(self, "Success", f"Created '{new}'.")

    def compute_score(self, method):
        if self.df is None: return
        selected = [item.text() for item in self.transform_vars.selectedItems()]
        if not selected:
            QMessageBox.warning(self, "No Variables Selected",
                "Please select the variables you want to compute from the list.")
            return
        self.save_state()
        try:
            if method == 'z':
                for col in selected:
                    # FIX: Use transform() so the result preserves the original index
                    # and NaN rows remain NaN instead of causing a length mismatch.
                    x = self.df[col]
                    if not x.std(ddof=1) > 0:
                        self._rollback_state()
                        return QMessageBox.warning(self, "No Variation",
                            f"'{col}' has the same value in every row, so it has no z-scores.")
                    self.df[f"{col}_Z"] = (x - x.mean()) / x.std(ddof=1)
                    self.var_scales[f"{col}_Z"] = "Ratio"
            elif method == 'subtract':
                if len(selected) != 2:
                    self._rollback_state() 
                    return QMessageBox.warning(self, "Warning", "Please select exactly TWO variables to perform a subtraction (Var1 - Var2).")
                
                new_name = self.new_var_name.text().strip()
                if not new_name: 
                    self._rollback_state()
                    return QMessageBox.warning(self, "Warning", "Please provide a New Variable Name.")
                
                # Always the order of the variable list, whichever was clicked first
                selected.sort(key=[str(c) for c in self.df.columns].index)
                self.df[new_name] = self.df[selected[0]] - self.df[selected[1]]
                self.statusBar().showMessage(f"{new_name} = {selected[0]} − {selected[1]}", 15000)
                self.var_scales[new_name] = "Interval"
            else:
                new_name = self.new_var_name.text().strip()
                if not new_name: 
                    self._rollback_state()
                    return QMessageBox.warning(self, "Warning", "Please provide a New Variable Name.")
                
                _block = self.df[selected].apply(pd.to_numeric, errors='coerce')
                _k = len(selected)
                _nvalid = _block.notna().sum(axis=1)
                if method == 'sum':
                    # A total is only meaningful when every item was answered; skipping NaN would silently shrink the score.
                    self.df[new_name] = _block.sum(axis=1, min_count=_k).where(_nvalid == _k)
                    _n_na = int((_nvalid < _k).sum())
                    _rule = "all items must be answered"
                elif method == 'mean':
                    # Mean of the available items, requiring at least half of the items (the usual "50% rule", cf. SPSS MEAN.n)
                    _need = int(np.ceil(_k / 2))
                    self.df[new_name] = _block.mean(axis=1).where(_nvalid >= _need)
                    _n_na = int((_nvalid < _need).sum())
                    _rule = f"at least {_need} of {_k} items must be answered"
                if _n_na:
                    QMessageBox.information(self, "Missing items",
                        f"{_n_na} case(s) were set to missing on '{new_name}' because {_rule}.")
                self.var_scales[new_name] = "Interval"
                
            self.update_global_dropdowns()
            self.populate_data_tables()
        except Exception as e: 
            self._rollback_state()
            QMessageBox.critical(self, "Error", str(e))

    def create_interaction(self):
        if self.df is None: return
        v1 = self.inter_var1.currentText()
        v2 = self.inter_var2.currentText()
        if not v1 or not v2: return
        self.save_state()
        try:
            new_name = f"{v1}_x_{v2}"
            self.df[new_name] = self.df[v1] * self.df[v2]
            self.var_scales[new_name] = "Ratio"
            self.update_global_dropdowns()
            self.populate_data_tables()
            QMessageBox.information(self, "Success", f"Interaction variable created: {new_name}\n\nTip: for moderation analyses, mean-center the predictors (z-score or subtract the mean) BEFORE creating the product term; this reduces collinearity and makes the main effects interpretable at the average level of the other variable.")
        except Exception as e:
            self._rollback_state()
            QMessageBox.critical(self, "Error", str(e))

    def reverse_score(self):
        if self.df is None: return
        selected = [item.text() for item in self.reverse_vars.selectedItems()]
        if not selected:
            QMessageBox.warning(self, "No Variables Selected",
                "Please select the variables to reverse-score from the list.")
            return
        self.save_state()
        for col in selected: 
            new_col = f"{col}_Rev" if self.rev_new_var_chk.isChecked() else col
            self.df[new_col] = (self.scale_max.value() + self.scale_min.value()) - self.df[col]
            self.var_scales[new_col] = self.var_scales.get(col, "Interval")
        self.update_global_dropdowns()
        self.populate_data_tables()
        QMessageBox.information(self, "Success", "Reversed scoring applied successfully.")

    def remove_cases_by_filter(self):
        if self.df is None: return
        col = self.remove_filter_var.currentText()
        op = self.remove_filter_op.currentText()
        val_text = self.remove_filter_val.text().strip()
        if not col: return
        try:
            self.save_state()
            n_before = len(self.df)
            if op == "is missing":
                mask = self.df[col].isna()
            elif op == "contains":
                # regex=False: treat val_text as a literal substring, not a regex pattern.
                # This prevents accidental regex errors (e.g. user enters "[" or "(")
                # and guards against any future .query()/.eval() refactor introducing
                # arbitrary code execution. DO NOT change this to regex=True or .query().
                mask = self.df[col].astype(str).str.contains(val_text, na=False, regex=False)
            else:
                try:
                    num_val = float(val_text)
                    col_s = pd.to_numeric(self.df[col], errors='coerce')
                    ops = {"==": col_s == num_val, "!=": col_s != num_val, ">": col_s > num_val,
                           ">=": col_s >= num_val, "<": col_s < num_val, "<=": col_s <= num_val}
                    mask = ops.get(op, pd.Series([False]*len(self.df)))
                except ValueError:
                    if op == "==": mask = self.df[col].astype(str) == val_text
                    elif op == "!=": mask = self.df[col].astype(str) != val_text
                    else:
                        QMessageBox.warning(self, "Error", f"Operator '{op}' requires a numeric value.")
                        self._rollback_state(); return
            missing_kept = 0
            if op != "is missing":               # a missing value matches no condition, not even "!="
                missing_kept = int(self.df[col].isna().sum())
                mask = mask & self.df[col].notna()
            self.df = self.df[~mask].reset_index(drop=True)
            n_removed = n_before - len(self.df)
            self.update_global_dropdowns()
            self.populate_data_tables()   # refresh grid so deleted rows disappear
            QMessageBox.information(self, "Done", f"Removed {n_removed} case(s). Dataset now has {len(self.df)} rows."
                + (f"\n\n{missing_kept} case(s) with a missing value on '{col}' were kept. "
                   "Use 'is missing' to remove them." if missing_kept else ""))
        except Exception as e:
            QMessageBox.critical(self, "Error", str(e)); self._rollback_state()

    def remove_cases_by_index(self):
        if self.df is None: return
        idx_text = self.remove_row_indices.text().strip()
        if not idx_text: return
        try:
            self.save_state()
            rows_to_drop = set()
            for part in idx_text.replace(' ', '').split(','):
                if '-' in part:
                    lo, hi = part.split('-', 1)
                    rows_to_drop.update(range(int(lo) - 1, int(hi)))
                else:
                    rows_to_drop.add(int(part) - 1)
            valid_positions = [r for r in rows_to_drop if 0 <= r < len(self.df)]
            n_before = len(self.df)
            # Ensure RangeIndex so 0-based position == pandas position (same
            # contract as delete_selected_rows — see its docstring for rationale).
            if not isinstance(self.df.index, pd.RangeIndex) or list(self.df.index) != list(range(len(self.df))):
                self.df = self.df.reset_index(drop=True)
            # Use .iloc so we select by POSITION, not by label.
            actual_labels = self.df.iloc[list(valid_positions)].index.tolist()
            self.df = self.df.drop(index=actual_labels).reset_index(drop=True)
            n_removed = n_before - len(self.df)
            self.update_global_dropdowns()
            self.populate_data_tables()   # refresh grid so deleted rows disappear
            QMessageBox.information(self, "Done", f"Removed {n_removed} row(s). Dataset now has {len(self.df)} rows.")
        except Exception as e:
            QMessageBox.critical(self, "Error", str(e)); self._rollback_state()

    def create_dummy(self):
        if self.df is None: return
        col = self.dummy_var.currentText()
        method = self.dummy_method.currentText()
        if not col: return
        self.save_state()
        try:
            if "One-Hot" in method:
                dummies = pd.get_dummies(self.df[col], prefix=col, drop_first=False).astype(int)
                if self.df[col].isna().any():    # unknown category: missing on every dummy, not "none of them"
                    dummies = dummies.where(self.df[col].notna())
                for c in dummies.columns:
                    self.df[c] = dummies[c]
                    self.var_scales[c] = "Nominal"
            elif "Median" in method or "Mean" in method:
                numeric_series = pd.to_numeric(self.df[col], errors="coerce")
                if numeric_series.isna().all():
                    self._rollback_state()
                    QMessageBox.warning(self, "Non-Numeric Column",
                        "'" + col + "' contains only text values. "
                        "Use One-Hot Encoding for string variables.")
                    return
                if "Median" in method:
                    new_col = col + "_MedSplit"
                    self.df[new_col] = self._split_at(numeric_series, numeric_series.median())
                else:
                    new_col = col + "_MeanSplit"
                    self.df[new_col] = self._split_at(numeric_series, numeric_series.mean())
                self.var_scales[new_col] = "Nominal"
            self.update_global_dropdowns()
            self.populate_data_tables()
            QMessageBox.information(self, "Success", "Dummy variable created for " + col + ".")
        except Exception as e:
            self._rollback_state()
            QMessageBox.critical(self, "Error", "Could not create dummy: " + str(e))

    @staticmethod
    def _split_at(values, cut):
        """1 above the cut-off, 0 at or below it, and missing where the value is missing."""
        high = (values > cut).astype(int)
        return high.where(values.notna()) if values.isna().any() else high
