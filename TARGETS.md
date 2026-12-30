# What I decided before training anything

- Learn on hospital A. Hospital B stays shut until the end, because a warning that only works in the hospital it learned in is no use to the next one.
- One nurse with 8 patients can put up with **2 false alarms a day** from this. Every method gets that same budget, and the threshold gets set on hospital A.
- An alarm helped if sepsis started within 24 hours after it. After an alarm that patient stays quiet for 6 hours.
- The thing to beat is NEWS2, the early warning score NHS wards already use, as far as this data allows it.
- The model does not get told how many hours the patient has been in intensive care. In this data that number gives a lot away, and it says nothing about how the patient looks.

It works if, at hospital B, it catches at least 10 more patients in every 100 than NEWS2 without going over the budget.
