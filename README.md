# AgriVision AI

Eyes on every field, from seed to sale. CMR HACKFEST 4.0, problem statement 42, Team Nakshatra.

## Run it

Needs Node.js 20 or newer. No install step: the built app is in `dist/` and the server uses only Node.

    node server/server.mjs

Open the address it prints (usually http://localhost:8787). On Windows you can double-click `start.bat`,
on Mac or Linux run `./start.sh`.

To change code:

    npm install
    npm run dev          # http://localhost:5173, with the village server built in
    npm run build        # refreshes dist/
    npm test             # server rules
    node tests/keys.mjs  # no missing text in English, Telugu or Hindi

## Demo logins

| Role | ID | PIN |
|---|---|---|
| Farmer (plot P-106) | 9000000006 | 1111 |
| Field volunteer | volunteer | 2222 |
| Agriculture officer | officer | 3333 |
| Admin | admin | 4444 |
| Buyer | buyer | 5555 |

Farmers are 9000000001 to 9000000012. The "Fill demo login" button types these for you.

## A three-minute demo

1. Open the app, then **Watch the guided demo** and press "Do it" nine times.
2. Log in as the farmer, **Check**, tap the sample maize leaf. Show the heat map and say the AI runs on the phone.
3. In a second window log in as the officer, confirm the case, write advice. The farmer's screen updates by itself.
4. Farmer: **More, Basic phone**, send `TE` then `1` to show the answer without internet or a smartphone.
5. Admin: **Records**, "Check seals", then "Try tampering". **AI**: show the honest accuracy table.

Two windows need the village server and two separate browser windows (one normal, one private).

## Phones on the same Wi-Fi

Open the "On the same Wi-Fi" address the server prints, or scan the QR under **Admin, Phones**.
Phone browsers only allow the camera stream and microphone on https, so on plain Wi-Fi use
"Take a photo" (it opens the camera app and works). For the live animal watch, use the laptop,
or put the server behind an https tunnel.

## Real SMS (optional)

Use a spare Android phone with a SIM and the free "SMS Gateway for Android" app in local server mode:

    SMS_URL=http://PHONE_IP:8080 SMS_USER=... SMS_PASS=... SMS_POLL=1 node server/server.mjs

Demo numbers are never texted. **This path has not been tested against a real SIM**, and the field
names of the gateway's inbox are taken from its documentation.

## What is real and what is not

| Real | Simulated or limited |
|---|---|
| Leaf diagnosis by a neural network running in the browser | Satellite vigour values and cloud cover |
| Animal recognition with a general photo network | Night-time field footage was never tested |
| Grain grading from a photo (colour, size, shape) | Not a substitute for the procurement centre test |
| Weather from Open-Meteo when "live" is switched on | Built-in sample weather otherwise |
| Logins, roles, sealed records, live sync | Demo PINs; change them before real use |
| Scheme facts checked on 29 December 2026 | They change; confirm at the office |

**Leaf model accuracy on photos it never saw** (when the plot's crop is known, as in the app):
about 98% on lab-style photos, 65% on real field photos, 62% on rice photos from other collections.
It says "not sure" when its confidence is low, and an officer confirms every case.
It does not detect disease before symptoms show. Do not claim that it does.

## Deploy

GitHub:

    git init && git add . && git commit -m "AgriVision AI"
    git branch -M main && git remote add origin https://github.com/YOUR_NAME/agrivision-ai.git
    git push -u origin main

Vercel: import the repository; `vercel.json` already sets the build. Vercel hosts only the web app, so
each browser keeps its own records there. For shared logins and live sync, run the server on a laptop
or any Node host.

## Layout

    src/       screens (React)         server/   village server (Node, no packages)
    shared/    rules used by both      ml/       how the leaf model was trained
    tests/     checks                  public/   icons and app manifest
