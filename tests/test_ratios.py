from __future__ import annotations

import unittest

from fandi import ratios


def _base(**overrides):
    snapshot = {
        "revenue": 1_000_000.0, "net_income": 100_000.0, "equity": 500_000.0,
        "assets": 2_000_000.0, "current_assets": 300_000.0,
        "current_liabilities": 150_000.0, "debt": 200_000.0, "cash": 50_000.0,
        "gross_profit": 400_000.0, "operating_income": 150_000.0,
        "ebit": 150_000.0, "ebitda": 200_000.0, "interest": 10_000.0,
        "fcf": 80_000.0, "fcf_basis": "TTM",
    }
    prior = {"revenue": 800_000.0, "net_income": 80_000.0,
             "equity": 450_000.0, "assets": 1_800_000.0}
    info = {
        "marketCap": 1_000_000.0, "sharesOutstanding": 1_000.0,
        "currency": "IDR", "financialCurrency": "IDR",
        "sector": "Industrials", "industry": "Machinery",
        "dividendRate": 30.0, "longName": "Test Company",
    }
    data = {
        "info": info, "price": 1_000.0, "price_original": 1_000.0,
        "shares": 1_000.0, "snapshot": snapshot, "prior": prior,
        "prior_growth": prior, "flow_factor": 1.0, "fx_now": 1.0,
        "rows": [], "notes": [], "period": __import__("pandas").Timestamp("2025-12-31"),
        "frequency": "annual", "currency": "IDR", "financial_currency": "IDR",
    }
    for key, value in overrides.items():
        if isinstance(data.get(key), dict) and isinstance(value, dict):
            data[key] = {**data[key], **value}
        else:
            data[key] = value
    return data


class RatioTests(unittest.TestCase):
    def test_metrics(self):
        metrics = ratios.compute_metrics(_base())
        values = metrics["ratios"]
        self.assertAlmostEqual(values["P/E"], 10.0, places=4)
        self.assertAlmostEqual(values["P/B"], 2.0, places=4)
        self.assertAlmostEqual(values["P/S"], 1.0, places=4)
        self.assertAlmostEqual(values["ROE"], 21.0526, places=3)
        self.assertAlmostEqual(values["ROA"], 5.2631, places=3)
        self.assertAlmostEqual(values["DER"], 0.4, places=4)
        self.assertAlmostEqual(values["Dividend Yield"], 3.0, places=4)
        self.assertAlmostEqual(values["Operating Margin"], 15.0, places=4)
        self.assertAlmostEqual(values["GPM"], 40.0, places=4)
        self.assertAlmostEqual(values["Earnings Yield"], 10.0, places=4)
        self.assertAlmostEqual(values["Current Ratio"], 2.0, places=4)
        self.assertAlmostEqual(values["Revenue Growth"], 25.0, places=4)
        self.assertAlmostEqual(values["EPS Growth"], 25.0, places=4)
        self.assertAlmostEqual(values["PEG Ratio"], 0.4, places=4)
        self.assertAlmostEqual(values["FCF Yield"], 8.0, places=4)
        self.assertAlmostEqual(values["Net Debt/EBITDA"], 0.75, places=4)
        self.assertAlmostEqual(values["Interest Coverage"], 15.0, places=4)
        self.assertEqual(metrics["coverage"], len(ratios.RATIO_KEYS))

    def test_usd_reporting_is_converted(self):
        data = _base(
            fx_now=18_000.0,
            price=1_000_000.0,
            info={"marketCap": 1_000_000_000.0, "sharesOutstanding": 1_000.0,
                  "sector": "Energy", "industry": "Oil & Gas",
                  "financialCurrency": "USD", "currency": "IDR",
                  "dividendRate": 30_000.0},
            snapshot={"equity": 50_000.0, "revenue": 100_000.0,
                      "net_income": 10_000.0},
        )
        values = ratios.compute_metrics(data)["ratios"]
        self.assertAlmostEqual(values["P/B"], 1.1111, places=3)
        self.assertAlmostEqual(values["P/S"], 0.5556, places=3)
        self.assertAlmostEqual(values["P/E"], 5.5556, places=3)

    def test_absurd_multiple_is_discarded(self):
        data = _base(snapshot={"net_income": 1_000.0})
        metrics = ratios.compute_metrics(data)
        self.assertIsNone(metrics["ratios"]["P/E"])
        self.assertIsNone(metrics["ratios"]["Earnings Yield"])
        self.assertTrue(any("P/E di luar batas wajar" in note
                            for note in metrics["notes"]))

    def test_quarterly_flows_are_annualized(self):
        data = _base(flow_factor=4.0)
        values = ratios.compute_metrics(data)["ratios"]
        self.assertAlmostEqual(values["P/E"], 2.5, places=4)
        self.assertAlmostEqual(values["ROE"], 84.2105, places=3)

    def test_grading_sector_override(self):
        self.assertEqual(ratios.grade_ratio("P/S", 4.0, "Industrials"), "Buruk")
        self.assertEqual(ratios.grade_ratio("P/S", 4.0, "Technology"), "Biasa")
        self.assertEqual(ratios.grade_ratio("P/B", 2.5, "Technology"), "Baik")
        self.assertEqual(ratios.grade_ratio("DER", -0.5), "Buruk")

    def test_manual_override_is_not_destructive(self):
        metrics = ratios.compute_metrics(_base())
        ratio_data = {"TEST.JK": metrics["ratios"]}
        meta = {"TEST.JK": {"sector": "Industrials"}}
        original = ratio_data["TEST.JK"]["ROE"]
        evaluations, _, _, _ = ratios.evaluate_ratios(
            ratio_data, {"TEST.JK": {"ROE": "99"}}, meta
        )
        self.assertEqual(evaluations["TEST.JK"]["ROE"], "Baik")
        self.assertAlmostEqual(ratio_data["TEST.JK"]["ROE"], original, places=4)
