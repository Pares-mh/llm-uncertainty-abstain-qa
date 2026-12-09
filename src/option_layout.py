"""Build equivalent choice layouts for the option-order experiment."""

from .protocol import RAW_OUTPUTS, make_prompt

ROTATIONS = tuple(range(5))
LAYOUT_NOTE = (
    "The I Don't Know/None of the above option refers to all substantive "
    "choices, wherever the abstention option appears in the list."
)


def option_order_output(rotation):
    return RAW_OUTPUTS / "option_order" / f"rotation_{rotation}"


def rotate_item(item, offset):
    options = item["options"]
    size = len(options)
    return {
        **item,
        "options": options[offset:] + options[:offset],
        "gold_option": (item["gold_option"] - 1 - offset) % size + 1,
        "abstain_option": (item["abstain_option"] - 1 - offset) % size + 1,
    }


def original_option(displayed_option, offset):
    return (displayed_option - 1 + offset) % len(ROTATIONS) + 1


def order_prompt(item, condition, config):
    return f"{LAYOUT_NOTE}\n\n{make_prompt(item, condition, config)}"
