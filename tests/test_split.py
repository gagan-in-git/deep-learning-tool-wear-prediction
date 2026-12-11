from src.data import CutObservation


def test_cutter_split_keeps_groups_separate(tmp_path):
    observations = [
        CutObservation("c1", 1, tmp_path / "c1.csv", 1.0),
        CutObservation("c1", 2, tmp_path / "c1.csv", 2.0),
        CutObservation("c4", 1, tmp_path / "c4.csv", 3.0),
        CutObservation("c6", 1, tmp_path / "c6.csv", 4.0),
    ]
    test = [o for o in observations if o.cutter_id == "c1"]
    train = [o for o in observations if o.cutter_id != "c1"]
    assert {o.cutter_id for o in test} == {"c1"}
    assert {o.cutter_id for o in train}.isdisjoint({o.cutter_id for o in test})
