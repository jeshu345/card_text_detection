# main.py

import cv2
import easyocr
import re
import pandas as pd

reader = easyocr.Reader(['en'])

def is_valid_name(text):
    return (
        len(text.split()) >= 2 and
        not re.search(r"\d", text)
    )


def extract_card_data(ocr_results):
    data = {
        "card_holder_name": None,
        "card_holder_name_confidence": None,
        "designation": None,
        "designation_confidence": None,
        "company_name": None,
        "company_name_confidence": None,
        "mobile_phone_number": [],
        "mobile_phone_number_confidence": [],
        "email_address": None,
        "email_address_confidence": None,
        "website": None,
        "website_confidence": None,
        "address": None,
        "address_confidence": None
    }

    designation_keywords = [
        "manager","engineer","developer","director","founder",
        "ceo","cto","cfo","consultant","analyst","executive",
        "officer","proprietor","sales","marketing","operations",
        "architect","specialist",
        "ca","chartered accountant","advocate","lawyer",
        "doctor","dr","auditor"
    ]

    company_keywords = [
        "pvt","ltd","llp","inc","corp","solutions",
        "technologies","services","software","group","board"
    ]

    state_keywords = [
        "maharashtra","gujarat","karnataka","tamil nadu",
        "telangana","andhra pradesh","delhi","rajasthan","andhra pradesh", "tamil nadu", "karnataka", "kerala",
        "maharashtra", "telangana", "delhi", "gujarat","punjab", "rajasthan", "west bengal",
        "Andhra Pradesh","Arunachal Pradesh","Assam","Bihar","Chhattisgarh",
        "Goa","Gujarat","Haryana","Himachal Pradesh","Jharkhand","Karnataka",
        "Kerala","Madhya Pradesh","Maharashtra","Manipur","Meghalaya",
        "Mizoram","Nagaland","Odisha","Punjab","Rajasthan","Sikkim",
        "Tamil Nadu","Telangana","Tripura","Uttar Pradesh","Uttarakhand",
        "West Bengal","Delhi","Puducherry"
    ]

    address_keywords = [
        "road","rd","lane","street","complex","building",
        "near","opp","area","sector","flat","floor"
    ]

    city_pin_pattern = re.compile(r"[a-zA-Z\s]+[-,\s]*\d{6}")
    pin_pattern = re.compile(r"\b\d{6}\b")

    address_lines = []
    address_conf = []

    possible_name = None
    possible_name_conf = 0

    for _, text, conf in ocr_results:
        text = text.strip()
        text_lower = text.lower()

        if not text:
            continue

        if "gst" in text_lower:
            continue

        if "@" in text:
            data["email_address"] = text
            data["email_address_confidence"] = round(conf, 3)
            continue

        if re.search(r"\+?\d[\d\s\-]{8,}", text):
            data["mobile_phone_number"].append(text)
            data["mobile_phone_number_confidence"].append(conf)
            continue

        if re.search(r"(www\.|https?://)", text_lower):
            data["website"] = text
            data["website_confidence"] = round(conf, 3)
            continue

        if (
            data["designation"] is None and
            any(k == text_lower or k in text_lower for k in designation_keywords)
        ):
            data["designation"] = text
            data["designation_confidence"] = round(conf, 3)
            continue

        if (
            is_valid_name(text) and
            not any(k in text_lower for k in designation_keywords)
        ):
            if conf > possible_name_conf:
                possible_name = text
                possible_name_conf = conf
            continue

        if (
            data["company_name"] is None and
            any(k in text_lower for k in company_keywords)
        ):
            data["company_name"] = text
            data["company_name_confidence"] = round(conf, 3)
            continue

        if (
            any(k in text_lower for k in address_keywords) or
            city_pin_pattern.search(text) or
            pin_pattern.search(text) or
            any(state in text_lower for state in state_keywords)
        ):
            address_lines.append(text)
            address_conf.append(conf)

    if possible_name:
        data["card_holder_name"] = possible_name
        data["card_holder_name_confidence"] = round(possible_name_conf, 3)

    data["mobile_phone_number"] = " / ".join(data["mobile_phone_number"])

    if address_lines:
        data["address"] = ", ".join(address_lines)
        data["address_confidence"] = round(sum(address_conf)/len(address_conf), 3)

    return data


def run_ocr(image_path):
    return reader.readtext(image_path)
