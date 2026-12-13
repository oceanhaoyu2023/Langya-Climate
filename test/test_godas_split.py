"""Synthetic date/filename tests: python -m unittest test.test_godas_split"""
import unittest
from types import SimpleNamespace
from train.godas_split import (
    godas_start_index, filter_hindcast_dataset, filter_hindcast_moe_dataset,
    FINETUNE_FIRST_START, FINETUNE_LAST_START, TEST_FIRST_START, TEST_LAST_START,
)


def date(index):
    year, month = divmod(index, 12)
    return f"{1980 + year:04d}{month + 1:02d}"


def input_name(i):
    return f"{i}_GODAS_r1_{date(i)}-{date(i+11)}.npy"


def fusion_name(i):
    return f"{i}_In_{date(i)}-{date(i+11)}_Out_{date(i+12)}-{date(i+35)}.nc"


class TestGODASSplit(unittest.TestCase):
    def test_ranges(self):
        train = list(range(FINETUNE_FIRST_START, FINETUNE_LAST_START+1))
        test = list(range(TEST_FIRST_START, TEST_LAST_START+1))
        self.assertEqual(len(train), 205)
        self.assertEqual(len(test), 265)
        self.assertEqual(date(train[-1]+35), '199912')
        self.assertEqual(date(test[0]+12), '200101')
        self.assertEqual(date(test[-1]+35), '202412')
        self.assertLess(train[-1]+35, test[0])
        for i in range(541):
            self.assertEqual(godas_start_index(input_name(i)), i)
            self.assertEqual(godas_start_index(fusion_name(i)), i)
            self.assertEqual(0 <= i <= 204, i+35 <= 239)
            self.assertEqual(240 <= i <= 504, i+12 >= 252 and i+35 <= 539)

    def test_filter_input_pairs(self):
        ids = [0,204,205,239,240,504,505]
        dataset = SimpleNamespace(files_input=[input_name(i) for i in ids], files_output=ids)
        filter_hindcast_dataset(dataset)
        self.assertEqual(dataset.files_output, [240,504])
        self.assertEqual(dataset.files_input, [input_name(240), input_name(504)])

    def test_filter_moe(self):
        dataset = SimpleNamespace(files=[fusion_name(i) for i in [204,205,239,240,504,505]])
        filter_hindcast_moe_dataset(dataset)
        self.assertEqual(dataset.files, [fusion_name(240), fusion_name(504)])

    def test_reject_wrong_dates(self):
        with self.assertRaises(ValueError):
            godas_start_index('239_GODAS_r1_200001-200012.npy')
        with self.assertRaises(ValueError):
            godas_start_index('204_In_199701-199712_Out_199801-200001.nc')


if __name__ == '__main__':
    unittest.main()
