from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import pandas as pd


MONTH_NAMES = {
    1: "January", 2: "February", 3: "March", 4: "April", 5: "May", 6: "June",
    7: "July", 8: "August", 9: "September", 10: "October", 11: "November", 12: "December",
}


@dataclass(frozen=True)
class TimeframeSpec:
    """One timeframe slice used for exports and the HTML map dropdown."""

    id: str
    label: str
    kind: str  # overall|month_avg|month|quarter_avg|quarter|semester_avg|semester

    # exact flavors
    year: Optional[int] = None
    month: Optional[int] = None
    quarter: Optional[int] = None
    semester: Optional[int] = None

    # average flavors
    years: Optional[List[int]] = None
    months: Optional[List[int]] = None


    # explicit year-month pairs (used to strictly respect per-year month selections)
    ym_pairs: Optional[List[tuple[int,int]]] = None
    def filter_df(self, df: pd.DataFrame) -> pd.DataFrame:
        if df is None or df.empty:
            return df
        if "year" not in df.columns or "month" not in df.columns:
            return df.iloc[0:0].copy()


        # Fast-path: explicit year-month pairs
        if self.ym_pairs:
            try:
                allowed = {int(y) * 100 + int(m) for (y, m) in self.ym_pairs}
                code = (df["year"].astype(int) * 100 + df["month"].astype(int))
                return df.loc[code.isin(allowed)].copy()
            except Exception:
                pass

        if self.kind == "overall":
            yms = _year_month_set(self.years, self.months)
            if not yms:
                return df
            mask = pd.Series(False, index=df.index)
            for y, m in yms:
                mask |= ((df["year"] == y) & (df["month"] == m))
            return df.loc[mask].copy()

        if self.kind == "month":
            if self.year is None or self.month is None:
                return df.iloc[0:0].copy()
            return df.loc[(df["year"] == int(self.year)) & (df["month"] == int(self.month))].copy()

        if self.kind == "month_avg":
            if self.month is None:
                return df.iloc[0:0].copy()
            years = self.years
            mask = (df["month"] == int(self.month))
            if years:
                mask &= df["year"].isin([int(y) for y in years])
            return df.loc[mask].copy()

        if self.kind == "quarter":
            if self.year is None or self.quarter is None:
                return df.iloc[0:0].copy()
            months = quarter_months(int(self.quarter))
            return df.loc[(df["year"] == int(self.year)) & (df["month"].isin(months))].copy()

        if self.kind == "quarter_avg":
            if self.quarter is None:
                return df.iloc[0:0].copy()
            months = quarter_months(int(self.quarter))
            mask = df["month"].isin(months)
            if self.years:
                mask &= df["year"].isin([int(y) for y in self.years])
            return df.loc[mask].copy()

        if self.kind == "semester":
            if self.year is None or self.semester is None:
                return df.iloc[0:0].copy()
            months = semester_months(int(self.semester))
            return df.loc[(df["year"] == int(self.year)) & (df["month"].isin(months))].copy()

        if self.kind == "semester_avg":
            if self.semester is None:
                return df.iloc[0:0].copy()
            months = semester_months(int(self.semester))
            mask = df["month"].isin(months)
            if self.years:
                mask &= df["year"].isin([int(y) for y in self.years])
            return df.loc[mask].copy()

        return df


@dataclass
class TimeframePlan:
    include_overall: bool = True
    include_month_avg: bool = False
    include_month: bool = False
    include_quarter_avg: bool = False
    include_quarter: bool = False
    include_semester_avg: bool = False
    include_semester: bool = False

    # If empty, engine will default to "all present in selection" for that granularity.
    months_selected: List[int] = field(default_factory=list)  # 1-12
    quarters_selected: List[int] = field(default_factory=list)  # 1-4
    semesters_selected: List[int] = field(default_factory=list)  # 1-2

    def to_dict(self) -> Dict[str, object]:
        return {
            "include_overall": self.include_overall,
            "include_month_avg": self.include_month_avg,
            "include_month": self.include_month,
            "include_quarter_avg": self.include_quarter_avg,
            "include_quarter": self.include_quarter,
            "include_semester_avg": self.include_semester_avg,
            "include_semester": self.include_semester,
            "months_selected": list(self.months_selected),
            "quarters_selected": list(self.quarters_selected),
            "semesters_selected": list(self.semesters_selected),
        }

    @staticmethod
    def from_dict(d: Dict[str, object]) -> "TimeframePlan":
        return TimeframePlan(
            include_overall=bool(d.get("include_overall", True)),
            include_month_avg=bool(d.get("include_month_avg", False)),
            include_month=bool(d.get("include_month", False)),
            include_quarter_avg=bool(d.get("include_quarter_avg", False)),
            include_quarter=bool(d.get("include_quarter", False)),
            include_semester_avg=bool(d.get("include_semester_avg", False)),
            include_semester=bool(d.get("include_semester", False)),
            months_selected=[int(x) for x in (d.get("months_selected", []) or [])],
            quarters_selected=[int(x) for x in (d.get("quarters_selected", []) or [])],
            semesters_selected=[int(x) for x in (d.get("semesters_selected", []) or [])],
        )


def quarter_months(q: int) -> List[int]:
    q = int(q)
    if q == 1:
        return [1, 2, 3]
    if q == 2:
        return [4, 5, 6]
    if q == 3:
        return [7, 8, 9]
    return [10, 11, 12]


def semester_months(s: int) -> List[int]:
    s = int(s)
    return [1, 2, 3, 4, 5, 6] if s == 1 else [7, 8, 9, 10, 11, 12]


def union_year_months(a: Dict[int, List[int]], b: Dict[int, List[int]]) -> Dict[int, List[int]]:
    out: Dict[int, List[int]] = {}
    for src in (a or {}, b or {}):
        for y, ms in src.items():
            out.setdefault(int(y), [])
            for m in ms:
                mi = int(m)
                if mi not in out[y]:
                    out[y].append(mi)
            out[y] = sorted(set(out[y]))
    return dict(sorted(out.items(), key=lambda kv: kv[0]))


def build_timeframes(plan: TimeframePlan, ym_union: Dict[int, List[int]]) -> List[TimeframeSpec]:
    """Build timeframe specs from a union year-month selection."""
    years = sorted(ym_union.keys())
    all_months = sorted(set(m for ms in ym_union.values() for m in ms))

    # If no timeframe toggles are set (edge case), default to overall.
    if not any([
        plan.include_overall,
        plan.include_month_avg,
        plan.include_month,
        plan.include_quarter_avg,
        plan.include_quarter,
        plan.include_semester_avg,
        plan.include_semester,
    ]):
        plan = TimeframePlan(include_overall=True)

    specs: List[TimeframeSpec] = []

    # Overall: respects selection window (union of delivery + pickup selections)
    if plan.include_overall:
        start_ym = _min_year_month(ym_union)
        end_ym = _max_year_month(ym_union)
        if start_ym and end_ym:
            label = f"Overall ({start_ym[0]}-{start_ym[1]:02d} to {end_ym[0]}-{end_ym[1]:02d})"
        else:
            label = "Overall"
        specs.append(TimeframeSpec(
            id="overall",
            label=label,
            kind="overall",
                ym_pairs=[(int(y), int(m)) for y, ms in ym_union.items() for m in (ms or [])],
        ))

    # Month Average
    if plan.include_month_avg:
        months = plan.months_selected or all_months
        for m in months:
            m = int(m)
            specs.append(TimeframeSpec(
                id=f"month_avg_{m:02d}",
                label=f"Month Avg – {MONTH_NAMES.get(m, str(m))}",
                kind="month_avg",
                month=m,
                ym_pairs=[(int(y), int(m)) for y in years if int(m) in set(ym_union.get(int(y), []))],
            ))

    # Month exact (year-month)
    if plan.include_month:
        months = plan.months_selected or all_months
        months_set = set(int(x) for x in months)
        for y in years:
            for m in sorted(set(ym_union.get(y, [])) & months_set):
                specs.append(TimeframeSpec(
                    id=f"month_{y}_{m:02d}",
                    label=f"Month – {y}-{m:02d}",
                    kind="month",
                    year=int(y),
                    month=int(m),
                ym_pairs=[(int(y), int(m))],
                            ))

    # Quarter Average
    if plan.include_quarter_avg:
        qs = plan.quarters_selected or [1, 2, 3, 4]
        for q in qs:
            specs.append(TimeframeSpec(
                id=f"quarter_avg_Q{int(q)}",
                label=f"Quarter Avg – Q{int(q)}",
                kind="quarter_avg",
                quarter=int(q),
                ym_pairs=[(int(y), int(m)) for y in years for m in quarter_months(int(q)) if int(m) in set(ym_union.get(int(y), []))],
            ))

    # Quarter exact
    if plan.include_quarter:
        qs = plan.quarters_selected or [1, 2, 3, 4]
        qs = [int(q) for q in qs]
        for y in years:
            ms = set(ym_union.get(y, []))
            for q in qs:
                if ms & set(quarter_months(q)):
                    specs.append(TimeframeSpec(
                        id=f"quarter_{y}_Q{q}",
                        label=f"Quarter – {y} Q{q}",
                        kind="quarter",
                        year=int(y),
                        quarter=int(q),
                ym_pairs=[(int(y), int(m)) for m in quarter_months(int(q)) if int(m) in set(ym_union.get(int(y), []))],
                                        ))

    # Semester Average
    if plan.include_semester_avg:
        ss = plan.semesters_selected or [1, 2]
        for s in ss:
            specs.append(TimeframeSpec(
                id=f"semester_avg_S{int(s)}",
                label=f"Semester Avg – S{int(s)}",
                kind="semester_avg",
                semester=int(s),
                ym_pairs=[(int(y), int(m)) for y in years for m in semester_months(int(s)) if int(m) in set(ym_union.get(int(y), []))],
            ))

    # Semester exact
    if plan.include_semester:
        ss = plan.semesters_selected or [1, 2]
        ss = [int(s) for s in ss]
        for y in years:
            ms = set(ym_union.get(y, []))
            for s in ss:
                if ms & set(semester_months(s)):
                    specs.append(TimeframeSpec(
                        id=f"semester_{y}_S{s}",
                        label=f"Semester – {y} S{s}",
                        kind="semester",
                        year=int(y),
                        semester=int(s),
                ym_pairs=[(int(y), int(m)) for m in semester_months(int(s)) if int(m) in set(ym_union.get(int(y), []))],
                                        ))

    # Keep stable ordering: overall -> month_avg -> month -> quarter_avg -> quarter -> semester_avg -> semester
    return specs


def _min_year_month(ym: Dict[int, List[int]]):
    if not ym:
        return None
    y = min(ym.keys())
    m = min(ym[y]) if ym.get(y) else None
    return (y, m) if m is not None else None


def _max_year_month(ym: Dict[int, List[int]]):
    if not ym:
        return None
    y = max(ym.keys())
    m = max(ym[y]) if ym.get(y) else None
    return (y, m) if m is not None else None


def _year_month_set(years: Optional[List[int]], months: Optional[List[int]]):
    if not years or not months:
        return []
    return [(int(y), int(m)) for y in years for m in months]
