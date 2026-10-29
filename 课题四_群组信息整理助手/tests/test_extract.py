# -*- coding: utf-8 -*-
"""中文解析、脱敏、别名、状态规则的单元测试。"""
from __future__ import annotations

import unittest
from pathlib import Path

from src.extract import (
    alias_name, canonicalize_query, detect_status, edition_compatible,
    extract_item_mentions, extract_message, hash_sender, mask_text,
    parse_chat_file, parse_chat_line, parse_chat_text, parse_edition,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class TestChatParsing(unittest.TestCase):
    def test_parse_bracketed_line(self):
        msg = parse_chat_line("[2026-09-03 10:12] 陈同学: 出台灯，20元", 1, "a.txt")
        self.assertIsNotNone(msg)
        self.assertEqual(msg.timestamp, "2026-09-03 10:12")
        self.assertEqual(msg.sender, "陈同学")
        self.assertEqual(msg.text, "出台灯，20元")
        self.assertEqual(msg.source_file, "a.txt")

    def test_parse_unbracketed_line(self):
        msg = parse_chat_line("2026-09-11 16:00 浩同学: 出电风扇，30元", 2, "b.txt")
        self.assertIsNotNone(msg)
        self.assertEqual(msg.timestamp, "2026-09-11 16:00")
        self.assertEqual(msg.sender, "浩同学")

    def test_parse_invalid_and_blank_lines(self):
        messages, errors = parse_chat_text("随便说一句\n\n[2026-13-40 99:99] 某人: 出东西")
        self.assertEqual(messages, [])
        self.assertEqual(len(errors), 2)

    def test_main_chat_file_coverage(self):
        path = PROJECT_ROOT / "data" / "raw" / "chat_2026_09.txt"
        messages, errors = parse_chat_file(path)
        self.assertGreaterEqual(len(messages), 120)
        self.assertEqual(errors, [])
        self.assertTrue(all(m.timestamp and m.sender and m.text for m in messages))


class TestPrivacy(unittest.TestCase):
    def test_mask_phone_wechat_qq_email(self):
        raw = "电话13800138000，微信:wxid_abc123，QQ:123456789，邮箱test@example.com"
        masked, counts = mask_text(raw)
        self.assertIn("138****8000", masked)
        self.assertNotIn("13800138000", masked)
        self.assertNotIn("wxid_abc123", masked)
        self.assertNotIn("123456789", masked)
        self.assertNotIn("test@example.com", masked)
        self.assertIn("***@***", masked)
        self.assertEqual(counts["phone"], 1)
        self.assertEqual(counts["wechat"], 1)
        self.assertEqual(counts["qq"], 1)
        self.assertEqual(counts["email"], 1)

    def test_mask_at_mentions(self):
        masked, counts = mask_text("谢谢@陈同学，也谢谢@李同学", {"陈同学": "用户A"})
        self.assertEqual(masked, "谢谢@用户A，也谢谢@某用户")
        self.assertEqual(counts["mention"], 2)

    def test_alias_and_hash_stability(self):
        self.assertEqual(alias_name(0), "用户A")
        self.assertEqual(alias_name(25), "用户Z")
        self.assertEqual(alias_name(26), "用户AA")
        self.assertEqual(hash_sender("陈同学", "salt"), hash_sender("陈同学", "salt"))
        self.assertNotEqual(hash_sender("陈同学", "salt"), hash_sender("李同学", "salt"))

    def test_real_messages_are_masked_before_storage(self):
        path = PROJECT_ROOT / "data" / "raw" / "chat_2026_09.txt"
        messages, _ = parse_chat_file(path)
        masked_all = [mask_text(m.text, {"陈同学": "用户A"})[0] for m in messages]
        joined = "\n".join(masked_all)
        self.assertNotRegex(joined, r"1[3-9]\d{9}")
        self.assertNotIn("@陈同学", joined)


class TestAliasesAndRules(unittest.TestCase):
    def test_book_alias_canonicalization(self):
        expanded, hits = canonicalize_query("高数上还有吗，线代呢")
        self.assertIn("高等数学上册", hits)
        self.assertIn("线性代数", hits)
        self.assertIn("高等数学上册", expanded)

    def test_parse_edition_and_compatibility(self):
        self.assertEqual(parse_edition("同济第七版，九成新"), "同济第7版")
        self.assertTrue(edition_compatible("", "同济第7版"))
        self.assertTrue(edition_compatible("同济第7版", "同济第7版"))
        self.assertFalse(edition_compatible("同济第7版", "同济第6版"))

    def test_extract_multiple_item_mentions(self):
        mentions = extract_item_mentions("出台灯20元，吉他260元，都可小刀")
        canon = {m.canonical for m in mentions}
        self.assertIn("台灯", canon)
        self.assertIn("吉他", canon)
        by_name = {m.canonical: m for m in mentions}
        self.assertEqual(by_name["台灯"].price, 20.0)
        self.assertEqual(by_name["吉他"].price, 260.0)

    def test_status_recognition(self):
        self.assertEqual(detect_status("高数上已出，谢谢大家")["status"], "sold")
        self.assertEqual(detect_status("已经出了")["status"], "sold")
        self.assertEqual(detect_status("打印纸拼单满员")["status"], "full")
        self.assertEqual(detect_status("线代已定")["status"], "reserved")
        self.assertEqual(detect_status("英语角已结束")["status"], "closed")

    def test_status_ignores_question_and_future(self):
        self.assertIsNone(detect_status("还有吗？"))
        self.assertIsNone(detect_status("自行车快出了"))
        self.assertIsNone(detect_status("我准备出了"))

    def test_category_and_listing_detection(self):
        sale = extract_message("出台灯，20元，八成新，东区3号楼", "2026-09-03 18:00", "用户A")
        self.assertEqual(sale["category"], "二手物品")
        self.assertTrue(sale["listing"])
        job = extract_message("招聘新媒体运营兼职，薪资150元/天，截止9月20日", "2026-09-10 09:30", "用户X")
        self.assertEqual(job["category"], "招聘")
        self.assertTrue(job["listing"])
        act = extract_message("英语角，时间：9月27日 19:00，地点：图书馆一楼，报名", "2026-09-11 10:30", "用户Y")
        self.assertEqual(act["category"], "活动")
        chat = extract_message("谢谢", "2026-09-11 17:00", "用户Z")
        self.assertEqual(chat["category"], "闲聊")
        self.assertFalse(chat["listing"])


if __name__ == "__main__":
    unittest.main()
