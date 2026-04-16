"""
Holiday Calendar — demand multiplier helper for SupplyChainEnv.
"""
from datetime import date, timedelta
from typing import Dict, List

US_HOLIDAYS: Dict[str, float] = {
    "New Year's Day":   1.20,
    "Valentine's Day":  1.15,
    "Easter":           1.10,
    "Mother's Day":     1.20,
    "Memorial Day":     1.10,
    "Father's Day":     1.15,
    "Independence Day": 1.25,
    "Labor Day":        1.10,
    "Halloween":        1.30,
    "Thanksgiving":     1.40,
    "Black Friday":     2.00,
    "Cyber Monday":     1.80,
    "Christmas Eve":    1.50,
    "Christmas Day":    1.60,
    "New Year's Eve":   1.25,
}

FIXED_HOLIDAYS: Dict[tuple, str] = {
    (1,  1):  "New Year's Day",
    (2, 14):  "Valentine's Day",
    (7,  4):  "Independence Day",
    (10, 31): "Halloween",
    (12, 24): "Christmas Eve",
    (12, 25): "Christmas Day",
    (12, 31): "New Year's Eve",
}


def _easter(year: int) -> date:
    a = year % 19
    b, c = divmod(year, 100)
    d, e = divmod(b, 4)
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month = (h + l - 7 * m + 114) // 31
    day   = ((h + l - 7 * m + 114) % 31) + 1
    return date(year, month, day)


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    first = date(year, month, 1)
    offset = (weekday - first.weekday()) % 7
    return first + timedelta(days=offset + 7 * (n - 1))


def holiday_dates(year: int) -> Dict[date, str]:
    holidays: Dict[date, str] = {}
    for (m, d), name in FIXED_HOLIDAYS.items():
        holidays[date(year, m, d)] = name
    holidays[_easter(year)] = "Easter"
    holidays[_nth_weekday(year, 5, 6, 2)] = "Mother's Day"
    last_may_mon = _nth_weekday(year, 5, 0, 4)
    if last_may_mon.month != 5:
        last_may_mon = _nth_weekday(year, 5, 0, 3)
    holidays[last_may_mon] = "Memorial Day"
    holidays[_nth_weekday(year, 6, 6, 3)] = "Father's Day"
    holidays[_nth_weekday(year, 9, 0, 1)] = "Labor Day"
    thanksgiving = _nth_weekday(year, 11, 3, 4)
    holidays[thanksgiving] = "Thanksgiving"
    holidays[thanksgiving + timedelta(days=1)] = "Black Friday"
    holidays[thanksgiving + timedelta(days=4)] = "Cyber Monday"
    return holidays


class HolidayCalendar:
    def __init__(self, years: List[int] = None):
        if years is None:
            years = list(range(2011, 2017))
        self._all: Dict[date, str] = {}
        for y in years:
            self._all.update(holiday_dates(y))
        self._dates: List[date] = sorted(self._all)

    def get_multiplier(self, d: date) -> float:
        name = self._all.get(d)
        return US_HOLIDAYS.get(name, 1.0) if name else 1.0

    def proximity_signal(self, d: date, window: int = 7) -> float:
        best = 0.0
        for hd in self._dates:
            diff = abs((d - hd).days)
            if diff <= window:
                score = 1.0 - diff / window
                if score > best:
                    best = score
        return best

    def is_holiday(self, d: date) -> bool:
        return d in self._all
