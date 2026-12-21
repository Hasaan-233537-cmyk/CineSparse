import unittest
from pathlib import Path
from streamlit.testing.v1 import AppTest
class StreamlitTests(unittest.TestCase):
    def test_app_interaction(self):
        test=AppTest.from_file(str(Path(__file__).resolve().parents[1]/'app.py'),default_timeout=120).run()
        self.assertFalse(len(test.exception),[x.message for x in test.exception])
        self.assertEqual(sum('<div class="movie">' in x.value for x in test.markdown),10)
        test.sidebar.number_input[0].set_value(2);test.sidebar.selectbox[0].set_value('mf')
        test.sidebar.select_slider[0].set_value(25)
        test.run()
        self.assertFalse(len(test.exception),[x.message for x in test.exception])
        self.assertEqual(sum('<div class="movie">' in x.value for x in test.markdown),10)
        self.assertTrue(any('Recommended for user 2' in x.value for x in test.subheader))
if __name__=='__main__':unittest.main()
