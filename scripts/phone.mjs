// Offers the phone test page on the local network, and nothing else of this project. Shows what the phones report.
//
// It has to be https: iPhones open pages from http in a safer mode that never compiles WebAssembly,
// which makes OpenCV about 20 times slower. Nobody vouches for the certificate made here, so phones warn about it.
import { execFileSync } from 'node:child_process'
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { networkInterfaces } from 'node:os'
import { fileURLToPath } from 'node:url'
import { build, preview } from 'vite'

const root = fileURLToPath(new URL('..', import.meta.url))
const folder = `${root}node_modules/.phone`
const outDir = `${folder}/page`, reports = `${folder}/reports`
const port = 5180
const addresses = Object.values(networkInterfaces()).flat().filter(({ family, internal }) => family === 'IPv4' && !internal).map(({ address }) => address)

/** Anyone on the network can send a report, so leave out the characters that control a terminal. */
const printable = (text) => String(text).slice(0, 300).replace(/\p{C}/gu, '')

/** Keeps the last report of every phone, by its address. */
const receive = {
  name: 'phone-reports',
  configurePreviewServer({ middlewares }) {
    middlewares.use('/report', (request, response) => {
      let text = ''
      request.on('data', (part) => { if (text.length < 100_000) text += part })
      request.on('end', () => {
        response.end()
        try {
          const report = JSON.parse(text)
          const from = request.socket.remoteAddress.replace(/[^\w.]/g, '-')
          writeFileSync(`${reports}/${from}.json`, JSON.stringify(report, null, 2))
          console.log(from, printable(report.now ? `now: ${report.now}` : report.steps?.at(-1)?.join(': ')))
        } catch {
          console.log('A report could not be read')
        }
      })
    })
  },
}

await build({ root, base: './', configFile: false, logLevel: 'warn', build: { outDir, emptyOutDir: true, rolldownOptions: { input: `${root}test/phone.html` } } })
mkdirSync(reports, { recursive: true })
const [key, cert] = [`${folder}/key.pem`, `${folder}/cert.pem`]
execFileSync('openssl', ['req', '-x509', '-newkey', 'rsa:2048', '-nodes', '-days', '7', '-subj', '/CN=opencv phone test', '-keyout', key, '-out', cert,
  '-addext', `subjectAltName=${['127.0.0.1', ...addresses].map((address) => `IP:${address}`).join()}`], { stdio: 'pipe' })
const https = { key: readFileSync(key), cert: readFileSync(cert) }
await preview({ root, configFile: false, plugins: [receive], build: { outDir }, preview: { host: true, port, strictPort: true, https } })
for (const address of addresses) console.log(`Open https://${address}:${port}/test/phone.html on a phone in the same network`)
