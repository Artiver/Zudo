from __future__ import annotations

from zudo.pipeline.phases.discovery import extract_include_targets, includedir_keeps


def test_extract_include_targets_all_directive_forms() -> None:
    text = "\n".join(
        [
            "#includedir /etc/sudoers.d",
            "@include /etc/sudoers.local",
            "@includedir  /opt/sudo/conf   ",  # trailing whitespace must be tolerated
            "# include /not/a/directive",
            "Defaults env_reset",
            "",
        ]
    )
    assert extract_include_targets(text) == [
        ("dir", "/etc/sudoers.d"),
        ("file", "/etc/sudoers.local"),
        ("dir", "/opt/sudo/conf"),
    ]


def test_includedir_keeps_honors_sudoers_skip_rules() -> None:
    assert includedir_keeps("/etc/sudoers.d/README") is True
    assert includedir_keeps("/etc/sudoers.d/backup.conf") is False  # contains '.'
    assert includedir_keeps("/etc/sudoers.d/README~") is False
    assert includedir_keeps("/") is False
