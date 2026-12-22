import unittest
from dataclasses import replace
from gags_venture_viability import VentureInputs, evaluate_venture, sensitivity_analysis, export_report_json
import json

class TestVentureViability(unittest.TestCase):
    def setUp(self):
        self.x = VentureInputs(name='Test venture', price=100, variable_cost=40,
            fixed_monthly_cost=120, starting_customers=10, monthly_new_customers=0,
            monthly_churn_rate=0, acquisition_cost_per_new_customer=0,
            initial_investment=0, initial_cash=1000, forecast_months=12,
            annual_discount_rate=0, tax_rate=0)

    def test_contribution_and_break_even(self):
        r = evaluate_venture(self.x)
        self.assertEqual(r['metrics']['contribution_per_customer'], 60)
        self.assertEqual(r['metrics']['break_even_customers_excluding_acquisition'], 2)

    def test_exact_cash_flow_and_npv(self):
        r = evaluate_venture(self.x)
        self.assertEqual(r['metrics']['npv'], 5760)
        self.assertEqual(r['metrics']['final_cash_balance'], 6760)
        self.assertEqual(r['monthly_forecast'][0]['net_operating_cash_flow'], 480)

    def test_churn(self):
        r = evaluate_venture(replace(self.x, monthly_churn_rate=.1, forecast_months=1))
        self.assertAlmostEqual(r['monthly_forecast'][0]['customers'], 9)

    def test_nonpositive_contribution(self):
        r = evaluate_venture(replace(self.x, price=30))
        self.assertIsNone(r['metrics']['break_even_customers_excluding_acquisition'])
        self.assertIn('nonpositive', r['decision_gate'])

    def test_cash_shortfall(self):
        r = evaluate_venture(replace(self.x, initial_cash=0, initial_investment=10000))
        self.assertIn('funding shortfall', r['decision_gate'])

    def test_invalid_inputs(self):
        for x in (replace(self.x, monthly_churn_rate=1.2), replace(self.x, price=float('nan')),
                  replace(self.x, forecast_months=0), replace(self.x, evidence={'price': 'guaranteed'})):
            with self.subTest(x=x), self.assertRaises(ValueError):
                evaluate_venture(x)

    def test_evidence_gate(self):
        r = evaluate_venture(self.x)
        self.assertIn('VALIDATE', r['decision_gate'])
        good = {k:'validated' for k in r['evidence_status']}
        self.assertIn('PILOT REVIEW', evaluate_venture(replace(self.x, evidence=good))['decision_gate'])

    def test_reproducible_and_json(self):
        a, b = evaluate_venture(self.x), evaluate_venture(self.x)
        self.assertEqual(a, b)
        self.assertEqual(json.loads(export_report_json(a)), a)

    def test_sensitivity(self):
        rows = sensitivity_analysis(self.x)
        self.assertEqual(len(rows), 5)
        self.assertEqual(rows[0]['npv_base'], evaluate_venture(self.x)['metrics']['npv'])

if __name__ == '__main__':
    unittest.main()
