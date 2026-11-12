"""Lightweight, explicit numeric scoring rules for the bounded reasoning probe."""

from decimal import Decimal, InvalidOperation
import re


def normalize_number(text):
    try:
        return str(Decimal(text.replace(",", "").strip()).normalize())
    except InvalidOperation:
        return None


def final_number(text):
    matches = re.findall(r"####\s*([-+]?\d[\d,]*(?:\.\d+)?)", text)
    if not matches:
        matches = re.findall(r"\\boxed\{\s*([-+]?\d[\d,]*(?:\.\d+)?)\s*\}", text)
    return normalize_number(matches[-1]) if matches else None


def last_number(text):
    matches = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", text)
    return normalize_number(matches[-1]) if matches else None
