# Devpost text (Track 2)

Replace everything in [brackets] before submitting. Only claim what has been tested on a real call.

**Name:** The Neverending Song

**Tagline:** Call a washed-up bandleader, sing five bad seconds, and hear yourself in the band.

**Try it:** [phone number] · [web address] · [video link] · [repository link]

## Inspiration
Plenty of people love music and never join in, because they believe they can't sing. A phone call is a kind place
to start: no stage, no app, no audience.

## What it does
You call and meet Barnaby Brass, an AI bandleader past his best. The band counts you in, you sing "la la la" or
"boom, tss" for five seconds, and a few seconds later you hear yourself, in tune and on the beat, with a band behind
you and earlier callers singing along. If you say yes, a person listens to your part and adds it to the song for the
next caller. If you say "delete my voice", it's gone.

We imagine it on wedding and birthday invitations: one phone number, and the guests make the song together.

## How we built it
Speech recognition turns a call into words, which throws the melody away. So one call moves between two Twilio products:

- **Conversation Relay** runs the conversation: Barnaby's voice, speech recognition, interruptions and key presses.
- **Bidirectional Media Streams** is the studio: it plays the count-in, captures the raw singing and plays the mix.
- The `<Connect>` action URL hands the call from one to the other, and our server remembers where the call was.

The music engine is our own code (Python, NumPy, SciPy). It finds the notes in phone-quality audio, moves them to the
scale and the beat while keeping the voice, and mixes them with a band that is synthesised from scratch, so there is no
sampled or copyrighted music. Claude writes Barnaby's lines from measured facts, such as "came in late". Code, not the
model, decides consent, deletion, limits and when to hang up.

## Challenges
- Phone audio is narrow and noisy, so notes are easily heard an octave wrong.
- The first notes of a take could be lost in the handover from playback to recording. A simulated caller found it.
- People say yes in many ways, and "yes, erase it" is not a yes. Only a plain yes, or pressing 1, keeps a voice.

## What we learned
[Write this yourself after your first real calls: what surprised you when real people sang?]

## What's next
Private songs for a single event, more grooves, and Barnaby in Hindi and Spanish.

## Built with
Twilio Conversation Relay, Twilio Media Streams, Claude, Python, aiohttp, NumPy, SciPy, SQLite

AI coding tools were used to help build this project.
