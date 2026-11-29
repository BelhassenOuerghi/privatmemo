# What PrivatMemo does with your data

This page describes what the code does. It is not legal advice, and it does not claim more than the code delivers.

## The short version

- Your memories and conversations are stored in your browser. This project has no database of them.
- To write a reply, your message is sent to a language-model provider, together with the few memories chosen for it and the most recent turns. A message that looks worth remembering is sent a second time, with closely related memories, so a model can extract what to remember. The Memory Inspector shows both for every reply.
- There is no account. No email address or password is collected.

PrivatMemo does **not** claim that nothing leaves your device. In the standard mode described here, each message does. A mode where the model runs in the browser and nothing leaves it is planned, and is labelled as planned wherever it is mentioned.

## Where each thing goes

| Data                                                                                                              | Where it is stored                                  | Who else sees it                                                                                                                                              |
| ----------------------------------------------------------------------------------------------------------------- | --------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Your first name, companions, conversations, memories                                                              | IndexedDB in your browser                           | Nobody, until you send a message (next rows)                                                                                                                  |
| The prompt for one reply: companion description, the memories chosen for this message, recent turns, your message | Not stored by this project                          | The model provider that writes the reply, under that provider's own terms                                                                                     |
| The extraction request: your message again, and at most eight memories that are closely related to it             | Not stored by this project                          | The same kind of model provider. It is only made when a model wrote the reply and the message looks worth remembering. Unrelated memories are never included. |
| Your network (IP) address                                                                                         | Not stored                                          | The hosting service (Cloudflare), as with any website                                                                                                         |
| A daily request counter                                                                                           | A Cloudflare Durable Object, deleted after two days | Nobody else. See below.                                                                                                                                       |

### The request counter

To share a free budget fairly, the server counts requests per visitor per day. A visitor is an IPv4 address or an IPv6 /64 prefix. The counter is keyed by a hash of that address, salted with a random value that is created inside that day's counter, never leaves it, and is deleted with it. So the address is not stored, the stored keys cannot be recomputed from an address by anyone, and they cannot be linked from one day to the next.

## Model providers

Replies are written by one of these, tried in this order: Groq, Cloudflare Workers AI, OpenRouter. Which one answered is shown in the Inspector for every reply. Some of these companies are based in the United States. What they log or retain is governed by their terms, not by this project.

When no provider is configured, the server refuses the request and the reply is scripted in your browser. The Inspector then says that the prompt was sent to the PrivatMemo server but no model answered. When the server cannot be reached at all, it says that nothing was sent.

## What the server logs

The Worker logs errors with the request path and the error message, and provider failures with the provider's name and HTTP status. It never logs request bodies, so no message or memory is written to a log, and it never logs a provider's own error text, which can echo the prompt.

## What the page can connect to

The site sends a Content-Security-Policy with `connect-src 'self'`. Your browser enforces it: the page cannot send data to any origin other than its own. Fonts are bundled with the app, so no font service is contacted.

## Your controls

- **See it:** the Memory page lists everything that is stored.
- **Correct it:** telling a companion something new replaces what it contradicts.
- **Delete it:** "Forget" removes one memory; "Erase everything on this device" removes your profile, conversations and memories.
- **Take it with you:** "Download my memory" saves everything as one JSON file, which can be imported on another device.

## Limits you should know about

- Browsers can clear a site's storage, for example when the device is low on space or after a long time without a visit. Download your memory if it matters to you.
- Anyone with access to your browser profile can read what is stored there.
- The export file is plain JSON. Treat it like any other file that contains personal notes.
