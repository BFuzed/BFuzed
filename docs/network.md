# Network and keys

Who can reach BFuzed, who may manage it, and which port it uses. By default, only programs on this computer reach it. All of this is under **API** in the interface.

## Two rights, two secrets

| | Lets | Needed |
|---|---|---|
| **API key** | use the model | by other devices, when you say so |
| **Admin token** | manage the server: load, unload, settings, downloads, delete | by other devices, when you let them manage at all |

An API key never opens the managing. On this computer neither is needed.

## Let other devices in

**Network access** has three choices:

- **This computer only.** The default.
- **Local network, with an API key.** BFuzed makes a key at once. Devices in your network use the model with it. Programs on this computer go on without a key, unless you tick **Programs on this computer need it, too**.
- **Local network, without a key.** Everybody in your network can use your GPU and see the names of your models. Whoever comes from outside of your network needs a key all the same.

It applies at once. The page then lists the addresses of this computer, the likely one first, each ready to copy. `No other device has asked yet.` turns into the name of the first device that does.

BFuzed speaks `http`, not `https`. In your own network that is the usual way. Over the internet use a VPN or [a tunnel](#tunnels-and-proxies); never forward the port of BFuzed in your router.

### Firewall

**Windows** asks once, as soon as you choose access from the network for the first time. Choose **Allow**. If you choose Cancel, Windows blocks BFuzed for good and never asks again. BFuzed sees that and offers **Allow in Windows**. It also says so when your network is marked as Public.

**Linux** with a firewall:

```sh
sudo ufw allow 8816/tcp
sudo firewall-cmd --add-port=8816/tcp --permanent && sudo firewall-cmd --reload
```

The first line is for Ubuntu and Debian, the second one for Fedora.

## The API key

BFuzed makes a key, or you type one of your own: 8 to 200 letters, digits or signs, without spaces. Clients put it into their field "API key"; it is sent as `Authorization: Bearer <key>` or as `x-api-key: <key>`. Without it only `/health` answers, and the files of the interface, which then asks for the key.

**New key** makes another one at once. Clients with the old one are refused from then on, and devices that had shown it are signed out. The same holds for a new admin token.

After five different wrong keys a device has to wait for a minute, then longer, at most 15 minutes. This computer never waits.

In the terminal: `--api-key <key>`, or `--api-key-file <file>`, so that the key does not show in the list of running programs.

## Manage from other devices

Off by default: other devices see the state and use the model. Loading, settings, downloads and deleting stay on this computer.

Turned on, a device needs the **admin token** once. After that it is remembered. The list **Devices** shows it, and you can remove it there. A device with the token sees the same interface as you do here.

**Ask for the admin token** turned off means: everybody in your network can change settings, download and delete models.

### On your phone

**On your phone** shows a code to scan with the camera. It holds the address, and the token if managing is on. The phone has to be in the same network. The interface has a form for small screens.

## The port

BFuzed listens on port 8816. Another number: **API**, **Port**, or `bfuzed serve --port 8820`. The interface, the terminal and BFuzed Studio share one port, and the last choice is kept, wherever you made it. `--port default` goes back to 8816, the usual one.

While you type, the page says whether the number is free, and who uses it if not. Changing it needs no restart: running replies end on the old port, the interface follows automatically, and clients need the new address.

A command that names a port is the newest choice each time you use it: `--port 8820` in a script or a service sets 8820 again at every start. A port in a [configuration file](terminal.md#configuration-file) counts for the starts that name the file, and is not kept.

### When the port is taken

BFuzed never takes another port in silence, because your programs would then find nobody. It asks.

| Who holds the port | What happens |
|---|---|
| the BFuzed of this folder | nothing is asked: the running one opens |
| another BFuzed | you choose: open that one, or start this one on the next free port |
| another program | its name is shown, and the next free port is offered |
| Windows itself (Hyper-V, WSL, Docker keep ranges of ports) | the same |

In the interface **Keep it from now on** keeps the new port. In the terminal the question is answered with Enter or with another number, and that port is kept, too. When nobody can answer (a script, a service), BFuzed ends with code 3 and says which port is free; `--port auto` takes it without asking.

## Another name for this computer

BFuzed knows its addresses, `localhost`, and the name of the computer, also with `.local` or the ending of your network. Asked for by any other name, one from your router or a hosts file for example, it answers `403`: `This server does not know itself by the name ...`. Add the name under **Allow other websites**, written like `http://ai.home.example`, or let the program send the API key. Without this rule a website could reach your server through a name that leads to it.

With `--host 192.168.1.20` BFuzed listens on this one address of the computer only.

## Websites

A page in your browser may use the model only when it comes from this computer; browser extensions may, too. Any other page is refused, also when it runs in your own browser: otherwise every website you open could use your GPU.

For a web application on another address: **API**, **More**, **Allow other websites**. Add its address (`https://chat.example.org`), or allow all. Many programs call this CORS.

## Tunnels and proxies

What comes through a tunnel or a proxy on this computer (cloudflared, ngrok, Tailscale, nginx, `ssh -R`) looks as if it came from this computer. BFuzed recognizes that and treats it as another device: it always needs the API key, is refused as long as there is none, and cannot manage without the token. The other way round, somebody who has signed in to this computer with `ssh -L` counts as sitting in front of it: see [Linux and servers](linux.md#use-it-from-your-own-computer).

If yours is not recognized, turn on **API**, **More**, **Behind a proxy** ([details](settings.md#behind-a-proxy)): then every client counts as another device.

A proxy is also the way to `https`. The shortest one is Caddy, with this in its file:

```text
ai.example.org {
    reverse_proxy 127.0.0.1:8816
}
```

BFuzed needs an API key for that, for example with `--api-key-file key.txt`; the network access can stay **This computer only**, because the proxy runs on the same computer. Write `https://ai.example.org` under **Allow other websites**, so that BFuzed knows its new name.

Programs in containers on this computer use the model like any program here. For managing, and for files by their path, they count as another device.

## Images and files by address

A request may name an image, a video or a document by its web address or by its path. A program on this computer may name any. Other devices may name only the hosts and folders that you list under **API**, **More**; otherwise they send the file itself inside the request.
