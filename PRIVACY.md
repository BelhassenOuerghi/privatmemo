# What PrivatMemo does with your data

This page describes what the code does. It is not legal advice, and it does not claim more than the code delivers.

## The short version

- Your memories and conversations are stored in your browser. This project has no database of them.
- To write a reply, your message is sent to a language-model provider, together with your first name, the few memories chosen for it and the most recent turns. Most messages that mention you (I, me, my) and are not a plain question are then sent a second time, with up to eight stored memories that look related, so a model can extract what to remember. For every reply, the Memory Inspector names the memories that were sent and shows the size of each request.
- There is no account. No email address or password is collected.

PrivatMemo does **not** claim that nothing leaves your device. In the standard mode described here, each message does. A mode where the model runs in the browser and nothing leaves it is planned, and is labelled as planned wherever it is mentioned.

## Where each thing goes

| Data                                                                                                                                        | Where it is stored                                                   | Who else sees it                                                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| ------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Your first name, companions, conversations, memories, and the Inspector record of each reply                                                | IndexedDB in your browser                                            | Nobody, except for the parts that are sent when you send a message (next rows)                                                                                                                                                                                                                                                                                                                                                                                                               |
| The prompt for one reply: the companion's description, your first name, the memories chosen for this message, recent turns, your message    | Not stored by this project                                           | The model provider that writes the reply, under that provider's own terms                                                                                                                                                                                                                                                                                                                                                                                                                    |
| The extraction request: your message again, and the text of up to eight stored memories that the similarity measure scores as related to it | Not stored by this project                                           | A model provider, as above. The request is made when a model wrote the reply and the message passes an on-device check. That check lets through most messages that mention you (I, me, my) or state a fact about you, unless they are very short or a plain question. Related is decided by the sentence model when it is running, and by matching words otherwise. Neither is exact, so a memory that is not really related can be included. The Inspector names each memory that was sent. |
| Your network (IP) address                                                                                                                   | Not stored                                                           | The hosting service (Cloudflare), as with any website                                                                                                                                                                                                                                                                                                                                                                                                                                        |
| A daily request counter                                                                                                                     | A Cloudflare Durable Object, deleted two days after it is first used | Nobody else. See below.                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |

### The request counter

To share a free budget fairly, the server counts requests per visitor per day. A visitor is an IPv4 address or an IPv6 /64 prefix. The counter is keyed by a hash of that address, salted with a random value that is created inside that day's counter, never leaves it, and is deleted with it. So the address is not stored, the stored keys cannot be recomputed from an address by anyone, and they cannot be linked from one day to the next.

## Model providers

Replies are written by one of these, tried in this order: Groq, Cloudflare Workers AI, OpenRouter. Some of these companies are based in the United States. What they log or retain is governed by their terms, not by this project.

OpenRouter is a router. With the default setting it chooses one of its free models and forwards the prompt to the company that hosts that model, so the prompt reaches OpenRouter and a model host of its choosing. For every reply the Inspector shows which provider answered, and the model name that provider reported if it reported one.

When no model answers, the reply is scripted in your browser, and the Inspector says that the prompt was sent to the PrivatMemo server, which may have passed it on to a model provider, but that no model answered. Three things can lie behind that. If no provider is configured, the prompt went no further than the server. If the server refused the request itself, because the daily quota was used up or because it does not accept the request, the prompt went no further either. Otherwise the server passed it on before giving up: a provider that is busy, or too slow, has still received it. The Inspector does not yet say which of the three happened ([#39](../../issues/39)). When the server cannot be reached at all, it says that nothing was sent.

## What the server logs

The Worker logs errors with the request path and the error message, and provider failures with the provider's name and HTTP status. It never logs request bodies, so no message or memory is written to a log, and it never logs a provider's own error text, which can echo the prompt.

## The sentence model

To find memories by meaning, the app runs a small sentence-embedding model in your browser. The model and its runtime, about 36 MiB together, come from this site itself, not from a model hub. The model's files are checked against a pinned checksum before they are used; the runtime is part of the app's own build. After the first visit they are served from your browser's cache where the browser keeps one. Your text is not sent anywhere to be embedded.

The download starts when you open the app itself, not on the start page, and is skipped when your browser asks sites to save data. Without the model, and for a message that is mostly in a script the model cannot read, the app finds memories by matching words. For a message in another language this finds little either way: what is stored is in English. Its "How it works" page says which of the two is in use, and the Inspector says it for every reply.

## What the page can connect to

The site sends a Content-Security-Policy with `connect-src 'self'`. Your browser enforces it: the page cannot send data to any origin other than its own. Fonts are bundled with the app, so no font service is contacted. The policy also permits compiling WebAssembly, which the sentence model needs; it does not allow scripts from anywhere else.

## Your controls

- **See it:** the Memory page lists every memory. Conversations are in the chat, and the Inspector shows what was recorded for each reply.
- **Correct it:** a new statement replaces a stored memory when it gives a new value for the same thing (a new city replaces the old one), when it is the exact denial of it, or when the model that extracts memories says it replaces it. Other contradictions are stored side by side, and you can delete the one that is out of date.
- **Delete it:** "Forget" deletes one memory, so it is no longer recalled. The conversation it came from and the Inspector records of earlier replies keep their text, and recent turns of a conversation are still sent with new messages. "Erase everything on this device" removes your profile, conversations, Inspector records and memories.
- **Take it with you:** "Download my memory" saves your name, your companions, your memories and the text of your conversations as one JSON file, which can be imported on another device. Inspector records are not part of the file.

## Limits you should know about

- Browsers can clear a site's storage, for example when the device is low on space or after a long time without a visit. Download your memory if it matters to you.
- Anyone with access to your browser profile can read what is stored there.
- The export file is plain JSON. Treat it like any other file that contains personal notes.
- PrivatMemo is used in one tab at a time. Opening the app in a second tab pauses the first: it shows a notice, changes nothing, and gives up a reply that was being written, so that an erase in the tab you are using cannot be undone by another one. The paused tab carries on when you ask it to, and in most browsers by itself when the other tab is closed. This relies on a browser feature (Web Locks, with BroadcastChannel as a fallback); in a browser with neither, tabs are not coordinated and can overwrite each other.
