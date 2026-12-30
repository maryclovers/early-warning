# Early warning from vital signs

Imagine a patient on a ward with a little sensor on. It knows their heart rate, their breathing, their oxygen, their temperature and their blood pressure. They are about to get sepsis and nobody has noticed yet. Can the numbers tell the nurse before it happens, and can they do it without going off all night for nothing? The second half of that question is the one that matters, because once an alarm has cried wolf enough times everybody stops listening to it.

I trained a model on 40,336 real intensive care stays, with the names taken off. It learned in one American hospital and I tested it in a different one that it had never seen.

## What happened

In the new hospital it warned about 297 of the 854 patients who went on to get sepsis, so 35 in every 100. Usually it did that 13 hours before. The price was about 1.3 false alarms a day for a nurse with 8 patients. NEWS2, which is the score NHS wards already use, warned about 22 in every 100.

I had written my target down first, in [TARGETS.md](TARGETS.md), and it was to beat NEWS2 by at least 10. By that rule I passed, 35 against 22. Honestly, I do not think I should have.

NEWS2 only comes in whole numbers. The nearest it could get to my false alarm budget was well under it, so it was being quieter than my model and of course it caught fewer. When I drew the whole curve and compared them at the same number of false alarms, 2 a day, it was about 43 against 36. So the real gap is about 7 in every 100. That is still worth something, and it is smaller than the number I could have put at the top of this page.

![What each method catches for the false alarms it makes](figures/curve.png)

The other thing is, only about 1 alarm in 10 was right. That sounds terrible until you remember that at any given hour almost nobody is about to get sepsis. Whether a nurse can live with it is not something I get to decide from my laptop.

## Why I do not talk about accuracy

At any hour in that hospital, 1.3% of the readings come from somebody who will have sepsis within 12 hours. A model that says "everybody is fine" all day long is 98.7% accurate and helps nobody. So I count what a nurse would count. How many patients did it warn about, how early, and how many times did it bother me for nothing?

A missed patient is worse than a false alarm, I think everybody agrees on that. But false alarms turn into missed patients when people start ignoring them, so I set a budget for them and did not pretend they are free.

## Choices I made

The data says how long each patient has been in intensive care, and that number helps a lot if you let the model see it. I left it out. It says nothing about how the patient looks, and I did not want a model that has mostly learned what day it is.

I also stop the clock when sepsis starts. A warning after that is no use to anybody and it would have made my score look better. The model only ever sees the hour it is in and the hours before it, and there is a test that checks that.

And when I moved it to the new hospital its false alarms dropped from 2 a day to 1.3 with the same setting. So a hospital would have to set its own level before using it. You cannot just pick it up and drop it in.

## What it cannot tell you

These are intensive care patients, who are watched all the time. On a normal ward the readings come every few hours and I would expect it to do worse. NEWS2 also had one hand tied behind its back here, because the data does not say whether somebody is on oxygen or how alert they are, and it uses both. And the data only says when doctors decided it was sepsis, which might be later than when it really began.

Nobody should use this on a patient.

## Run it

```bash
pip install -r requirements.txt
python data.py          # downloads 40,336 small files, so go and get some food
python train.py         # about 3 minutes
python -m pytest
```

Built by Clovers Akitoye with AI-assisted development. The data is the [PhysioNet Challenge 2019](https://physionet.org/content/challenge-2019/1.0.0/) (Reyna and colleagues), shared under the Open Database License (ODbL).
