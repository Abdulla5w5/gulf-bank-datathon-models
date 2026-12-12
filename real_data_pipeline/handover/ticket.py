"""Compare purchase sizes across customers using only fixed facts and earlier payments."""
import numpy as np
from features import read, _codes, _prior


def add_ticket_features(frame, card_ids, data):
    accounts = read(data, "accounts").set_index("account_id")
    salary = read(data, "customers").set_index("customer_id").monthly_salary
    income = accounts.customer_id.map(salary).reindex(card_ids).to_numpy(float)
    limit = accounts.principal_or_limit.reindex(card_ids).to_numpy(float)
    amount = frame.amount.to_numpy()
    frame["ticket_income"] = amount / np.where(income > 0, income, np.nan)
    frame["ticket_limit"] = amount / np.where(limit > 0, limit, np.nan)
    frame["ticket_week_limit"] = (amount + frame.sum_7d) / np.where(limit > 0, limit, np.nan)
    frame["ticket_price_income"] = frame.ctx_category_price - np.log(np.maximum(1, income) / 1000)
    frame["ticket_price_limit"] = frame.ctx_merchant_price - np.log(np.maximum(1, limit) / 2000)
    secs = (frame.ts - np.datetime64("2025-01-01")).dt.total_seconds().to_numpy(np.int64)
    card = _codes(np.asarray(card_ids))
    # Daily and monthly subscriptions often repeat a value on the same card.
    exact = np.rint(amount * 1000).astype(np.int64)
    frame["ticket_repeats"] = _prior(_codes(card, exact), secs, amount)[0]
    frame["ticket_same_clock"] = _prior(_codes(card, secs % 86400), secs, amount)[0]
    frame["ticket_clock_share"] = (_prior(secs % 86400, secs, amount)[0]+1) / (np.searchsorted(secs,secs)+1)
    frame["ticket_repeat_category"] = _prior(_codes(card, frame.category.to_numpy()), secs, amount, 7*86400)[0]
    frame["ticket_last_hour_small"] = _prior(card, secs, (amount < 2).astype(float), 3600)[1]
    frame["ticket_high_week"] = _prior(card, secs, (frame.ticket_limit > .05).to_numpy(float), 7*86400)[1]
