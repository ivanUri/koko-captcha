import unittest
import server

class LabTests(unittest.TestCase):
    def setUp(self):
        server.CHALLENGES.clear()

    def test_success_and_replay(self):
        fixture = server.issue()
        self.assertTrue(server.verify(fixture["id"], fixture["fixture"]))
        self.assertFalse(server.verify(fixture["id"], fixture["fixture"]))

    def test_wrong_answer_consumes_fixture(self):
        fixture = server.issue()
        self.assertFalse(server.verify(fixture["id"], "wrong"))
        self.assertFalse(server.verify(fixture["id"], fixture["fixture"]))

    def test_invalid_input(self):
        self.assertFalse(server.verify(None, []))

if __name__ == "__main__":
    unittest.main()
