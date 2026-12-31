"""Reads config.yaml: SETTINGS["train"]["lr"], SETTINGS["model"]["backbone"], ..."""
import pathlib

import yaml

SETTINGS = yaml.safe_load(pathlib.Path(__file__).with_name("config.yaml").read_text(encoding="utf-8"))
