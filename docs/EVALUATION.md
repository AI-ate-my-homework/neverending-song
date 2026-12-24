# Evaluation report

23 December 2026. Everything here ran on one Windows PC. **No real phone call, no real Claude reply and no listening
test has been done yet**, so the results say the parts work, not yet that the finished call does.

## Summary

| Area | Result |
|---|---|
| Automated checks | 169 passed, 3 skipped on purpose (clips shorter than one phone packet) |
| Of those, simulated phone calls and call-safety checks | 63 |
| Real voices, not used for tuning | singing recognised 95%, notes right 79%, no crashes in 488 runs |
| Security review | 3 rounds; serious findings fixed. The last 4 fixes have tests but were not reviewed again |

## Real voices

Public recordings of singers, beatboxers and speakers, sent through a simulated phone line. Method, data credits and all
numbers: [../bench/RESULTS.md](../bench/RESULTS.md).

| | Before | After |
|---|---|---|
| Singing recognised | 85% | 95% |
| Singing recognised, bad line | 61% | 93% |
| Notes right within one semitone | 66% | 79% |
| Notes right, bad line | 39% | 72% |
| Beatbox recognised as rhythm | 93% | 91% (slightly worse) |
| Talking recognised as not singing | 95% | 86% (worse) |

## Call scenarios

A pretend Twilio signs its requests, follows our TwiML and plays a scripted caller.

| Scenario | What must happen |
|---|---|
| Sings, says yes | Hears the mix; voice waits for approval; not public before that |
| Says no, mumbles, changes the subject, says "yes?" | Nothing is kept |
| "Yes, erase it", "yeah right", "okay forget it" | Nothing is kept |
| Says yes before the question was asked | Not consent; asked again |
| Changes their mind during the goodbye | Voice deleted |
| Asks "can you delete my voice?" then says "yes" | Never read as permission to keep |
| Refuses to sing | Offered an easier way, then the song so far, or a kind goodbye |
| Total silence | Two tries, then a kind goodbye |
| Beatboxes and uses only the keypad | Works without speech |
| Keeps asking for another go | Three takes at most |
| Hangs up while talking, singing or deciding | Nothing kept; line freed |
| Very long, strange or "ignore your instructions" speech | Call carries on |
| Music engine crashes | Barnaby blames his tape machine, one retry, polite end |
| Claude slow, down, refusing, or saying something unsafe | Scripted line instead |
| Hidden phone number | Can play, never kept, told why |
| Three calls at once | All finish; a fourth hears "studio is full" |
| Lost hang-up signals, dropped sockets, repeated webhooks | Line freed; no endless loop |
| Forged webhook or socket, reused pass | Refused |
| Daily minutes or caller limit reached | Refused without answering |

Engine stress inputs: empty, 0.1 s and 30 s audio, NaN and infinity, clipping, pure tone, white noise, chords, very quiet
voice, barks, touch tones, mains hum, heavy packet loss. None crashes or gives a mix above full scale.

## Security and privacy review

An independent AI reviewer attacked the server. The main findings, all fixed:

| Found | Fixed by |
|---|---|
| "Yes, erase it" and other phrases counted as consent | Only a plain yes, or 1, counts |
| A yes could be given before the question | Checked against what the caller had really heard |
| Withdrawal during the goodbye was ignored | Still listening until the call ends |
| Hidden callers shared one identity and could delete each other's voices | Hidden callers are never kept |
| Owner could not approve voices in a real browser | Header fixed; approved and rejected by real clicks in Chromium |
| Deleted audio stayed in a database side file | Scrubbed on delete |
| Costs were undercounted; a lost hang-up could close the line for a day | Whole minutes per call, capped, with a timed clean-up |
| Strangers could lock out the owner or fill the sockets | No lockout; passes are checked before a socket opens |

## Known limits

- The switch between Conversation Relay and Media Streams follows Twilio's documentation but has only met the simulator.
- About 1 in 7 talkers is treated as a singer. Barnaby avoids insisting that they sang.
- On bad lines about a quarter of notes are missed or wrong. Phrases over 4.8 seconds are cut.
- Barks, touch tones and played music are not rejected. A person has to catch them, and copyrighted tunes, on approval.
- No test covers how it sounds. That needs people.
- Consent is understood in English with a few Hindi and Spanish words. Anything else goes to the keypad question.
- One server process only: live calls are kept in memory, so a restart ends them.
- Hosting and Twilio keep their own logs, which this project does not control.

## Run it again

```
python -m pytest -n 4
```
