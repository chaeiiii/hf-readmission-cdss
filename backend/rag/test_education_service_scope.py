import unittest

from education_planner import EducationPlanner, S5_RISK_THRESHOLD


class EducationServiceScopeTests(unittest.TestCase):

    def setUp(self):
        self.planner = EducationPlanner()

        self.facts = {
            "confirmed_heart_failure": True,
            "confirmed_monitoring_plan": True,
        }

        self.data = {
            "confirmed_hf_type": "HFimpEF",
            "confirmed_discharge_medications": [
                {
                    "name": "empagliflozin",
                    "formulation": "tablet",
                    "drug_class": "SGLT2i",
                }
            ],
            "confirmed_followup_tests": [
                {"code": "serum_creatinine"},
                {"code": "serum_potassium"},
            ],
        }

    def test_service_scope(self):
        blocked_ids = {
            *(f"KN_{i:03d}" for i in range(6, 15)),
            *(f"KN_{i:03d}" for i in range(46, 53)),
            "KN_067", "KN_068", "KN_069", "KN_070",
        }

        for probability in (0.1, S5_RISK_THRESHOLD, 0.8):
            with self.subTest(probability=probability):
                plan = self.planner.plan(
                    self.facts,
                    self.data,
                    prediction={
                        "readmission_probability": probability
                    },
                    shap_top_features=[
                        "rx_sglt2i_pre48h_enteral"
                    ],
                )

                selected = {
                    row["module_id"]: row
                    for row in plan["selected"]
                }

                excluded = {
                    row["module_id"]: row
                    for row in plan["excluded"]
                }

                ids = {
                    kid
                    for row in plan["selected"]
                    for key in (
                        "direct_candidate_ids",
                        "rag_candidate_ids",
                    )
                    for kid in row[key]
                }

                self.assertNotIn("EDU_02c", selected)
                self.assertIn("EDU_02c", excluded)
                self.assertFalse(ids & blocked_ids)

                self.assertIn("EDU_02a", selected)
                self.assertIn("KN_002", ids)
                self.assertIn("KN_005", ids)

                self.assertIn("EDU_02b", selected)
                self.assertIn(
                    "confirmed_discharge_medications",
                    selected["EDU_02b"]["available_slots"],
                )

                self.assertIn("KN_058", ids)
                self.assertIn("KN_059", ids)
                self.assertIn("KN_063", ids)

                self.assertFalse(plan["runtime_use_enabled"])
                self.assertFalse(plan["patient_release_enabled"])


if __name__ == "__main__":
    unittest.main()
