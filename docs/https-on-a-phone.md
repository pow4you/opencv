# Your own https page on your phone

How to open a page from your computer on your phone over `https`, without a domain, a hosting service or an account. You need a Mac, a phone on the same Wi-Fi, and a project that uses Vite.

In this project, `npm run phone` does all of it for you.

## The steps

**1. Make a certificate.** Run this in your project's folder:

```bash
openssl req -x509 -newkey rsa:2048 -nodes -days 30 -subj "/CN=my test page" -addext "subjectAltName=IP:$(ipconfig getifaddr en0)" -keyout key.pem -out cert.pem
```

It makes two files:

- `cert.pem` is the certificate. It's like an ID card that says "I am 10.0.0.56", or whatever your computer's address is.
- `key.pem` is the secret that proves the card is yours. Keep it out of Git by adding `*.pem` to `.gitignore`.

`openssl` is already on every Mac. `ipconfig getifaddr en0` looks up your computer's address in the Wi-Fi. If that address changes, make a new certificate.

**2. Give it to Vite**, in `vite.config.js`:

```js
import { readFileSync } from 'node:fs'

export default {
  server: {
    host: true,
    https: { key: readFileSync('key.pem'), cert: readFileSync('cert.pem') },
  },
}
```

`host: true` lets other devices in. Without it, only your computer can open the page.

**3. Open it on your phone.** Start Vite as usual, and type the address it shows after "Network" into your phone, with `https://` in front.

The phone warns that the connection isn't private. In Safari, tap "Show Details", then "visit this website", then "Visit Website" (German: "Details einblenden", "diese Website besuchen", "Website öffnen").

## Why does the phone warn me?

`https` does two things. It **encrypts** what is sent, and it **proves who you are talking to**.

A certificate you make yourself encrypts just as well. But it's an ID card you printed at home, and nobody your phone trusts has vouched for it. Real websites get theirs from an organization that checks that the address is really theirs.

So continue only when it's your own page on your own network. Anywhere else, that warning can mean that somebody is listening in.

## Why is https faster?

Encryption doesn't make anything faster. It's `http` that makes iPhones **slower**, on purpose.

A browser can run a program in two ways:

- **Step by step:** read an instruction, do it, read the next one. This is like cooking from a recipe in a foreign language and looking up every word, every time.
- **Compiled:** translate the parts that run often into the processor's own language, once, and then use that. This is like translating the recipe first and then just cooking.

Compiling is much faster, but attackers like to aim at that part of a browser, because it creates new code while it runs. And with `http`, anyone on the same network could change a page on its way to you and slip in an attack.

So since iOS 27, iPhones don't compile anything on pages from `http`. The page still works, only step by step. The people who make Safari's engine [say this is intended](https://bugs.webkit.org/show_bug.cgi?id=324968), and call it Enhanced Security. It's the same in Chrome, because it uses Safari's engine on iPhones.

This is what it meant for finding a page in a photo of 12 megapixels, on the same iPhone with iOS 27.2:

| Address | Time per photo |
| --- | --- |
| `http://…` | 13.1 to 14.3 seconds |
| `https://…` | 0.65 to 0.68 seconds |

The browser doesn't say a word about it, so never measure speed on a phone over `http`. Your own computer doesn't have this problem with `http://localhost`, because nothing travels over a network there.

## Good to know

- While Vite runs with `host: true`, everyone on your Wi-Fi can read your project's files, not only the page. Stop it when you're done, and don't do this in a café. `npm run phone` only offers the finished page.
- Offline use needs a service worker, and browsers may refuse one when they don't trust the certificate. For that, use real hosting, or a tool like [mkcert](https://github.com/FiloSottile/mkcert), whose certificates your phone can learn to trust. That hasn't been tried here.
