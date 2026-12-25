package mimi;

import arc.Core;
import arc.ApplicationListener;
import arc.backend.headless.HeadlessApplication;
import arc.util.Log;
import mindustry.Vars;
import mindustry.core.Platform;
import mindustry.gen.Call;
import mindustry.net.Net;
import mindustry.net.NetworkIO;
import mindustry.net.Packets.ConnectPacket;
import mindustry.net.Packets.Connect;
import mindustry.net.Packets.Disconnect;
import mindustry.net.Packets.WorldStream;
import mindustry.net.Packets.StreamBegin;

import java.util.zip.InflaterInputStream;

import static mindustry.Vars.*;

/**
 * Phase 1 spike: prove a headless Java process can join a real Mindustry
 * server as a network client, using the game's own packet/serialization
 * classes (not a hand-written reimplementation of the wire protocol).
 *
 * Deliberately bypasses mindustry.core.NetClient's own handlers for every
 * packet whose default logic touches the client UI (ui.loadfrag, ui.join,
 * scene labels...): none of that exists headless. Each override here keeps
 * only the part of NetClient's real logic that matters (load the world,
 * mark the client loaded, send the connect confirmation) and drops the
 * cosmetic parts, instead of trying to fake an entire UI layer.
 */
public class BotClient implements ApplicationListener{
    static String host = "127.0.0.1";
    static int port = 6567;
    static String name = "MiMi";

    public static void main(String[] args){
        if(args.length >= 1) host = args[0];
        if(args.length >= 2) port = Integer.parseInt(args[1]);

        Vars.platform = new Platform(){};
        Vars.net = new Net(platform.getNet());

        new HeadlessApplication(new BotClient(), Throwable::printStackTrace);
    }

    @Override
    public void init(){
        Core.settings.setDataDirectory(Core.files.local("config"));
        loadLocales = false;
        headless = true;

        Vars.loadSettings();
        Vars.init();

        // Net.java's own stream-reassembly code (not NetClient) checks
        // ui.loadfrag.showingProgress() on every single chunk of the world
        // download, unconditionally, before even checking whether the download
        // is complete — so without a working stub here, every chunk after the
        // first throws and the download can never finish, regardless of which
        // packet listeners are overridden below. UI's real constructor needs a
        // graphics backend we don't have, so it is allocated without running
        // it; only the one field actually touched (loadfrag, and its own bar)
        // is given real, harmless instances.
        try{
            var allocator = sun.misc.Unsafe.class.getDeclaredField("theUnsafe");
            allocator.setAccessible(true);
            var unsafe = (sun.misc.Unsafe)allocator.get(null);
            Vars.ui = (mindustry.core.UI)unsafe.allocateInstance(mindustry.core.UI.class);
            var frag = new mindustry.ui.fragments.LoadingFragment();
            var bar = frag.getClass().getDeclaredField("bar");
            bar.setAccessible(true);
            var barInstance = new mindustry.ui.Bar();
            barInstance.set(() -> "", () -> 0f, arc.graphics.Color.white);
            bar.set(frag, barInstance);
            var loadfrag = mindustry.core.UI.class.getField("loadfrag");
            loadfrag.set(Vars.ui, frag);
        }catch(ReflectiveOperationException e){
            throw new RuntimeException(e);
        }

        Vars.netClient = new mindustry.core.NetClient();
        Vars.player = mindustry.gen.Player.create();
        Vars.player.name = name;

        content.createBaseContent();
        content.init();

        Log.info("[BotClient] content loaded, connecting to @:@", host, port);

        net.handleClient(Connect.class, packet -> {
            Log.info("[BotClient] Connect event received, sending join");

            var c = new ConnectPacket();
            c.name = name;
            c.locale = "en";
            c.mods = new arc.struct.Seq<>();
            c.mobile = false;
            c.versionType = mindustry.core.Version.type;
            c.color = arc.graphics.Color.white.rgba();
            c.usid = "AAAAAAAAAAA=";
            c.uuid = "AAAAAAAAAAA=";

            net.send(c, true);
        });

        net.handleClient(Disconnect.class, packet -> Log.info("[BotClient] Disconnected: @", packet.reason));

        // NetClient's default StreamBegin handler only drives the loading-screen
        // progress bar: nothing here matters for a headless bot.
        net.handleClient(StreamBegin.class, packet -> Log.info("[BotClient] receiving a stream of @ bytes", packet.total));

        net.handleClient(WorldStream.class, data -> {
            Log.info("[BotClient] received world data: @ bytes", data.stream.available());
            NetworkIO.loadWorld(new InflaterInputStream(data.stream));

            // The essential part of NetClient.finishConnecting(), minus the UI
            // calls (ui.join.hide(), ui.loadfrag.hide()) that crash headless.
            state.set(mindustry.core.GameState.State.playing);
            net.setClientLoaded(true);
            Core.app.post(Call::connectConfirm);
            Log.info("[BotClient] joined. Groups.player.size()=@", mindustry.gen.Groups.player.size());
        });

        net.connect(host, port, () -> Log.info("[BotClient] connect() callback fired"));
    }

    private int lastSent = 0;
    private float moveAngle = 0f;
    private boolean queuedBuild = false;

    @Override
    public void update(){
        if(player == null || player.dead() || player.unit() == null) return;

        var unit = player.unit();
        // Phase 3 spike: prove a real movement command, sent the same way the
        // actual client does (Call.clientSnapshot, which reports this unit's
        // position as authoritative), moves the unit server-side. A slow
        // circle around its spawn point is just something visibly not-zero;
        // real steering/pathing toward an AI-chosen goal is the next step.
        // Stops once a build is queued: Mindustry only builds a plan once the
        // unit stays close enough to it, same as a human would have to.
        if(!queuedBuild){
            moveAngle += 0.01f;
            unit.x += (float)Math.cos(moveAngle) * 0.6f;
            unit.y += (float)Math.sin(moveAngle) * 0.6f;
        }

        // Phase 4 spike: prove real building too. A real client never asks the
        // server to place a block directly -- it queues a BuildPlan on its own
        // unit (the same one control.input would queue from a mouse click) and
        // keeps reporting it every clientSnapshot; the server's own building
        // system does the rest (consumes resources, takes real time, confirms
        // with Call.constructFinish once done), the same as for a human.
        if(!queuedBuild){
            queuedBuild = true;
            var wall = content.block("copper-wall");
            int tx = (int)(unit.x / 8) + 2;
            int ty = (int)(unit.y / 8);
            unit.plans.addLast(new mindustry.entities.units.BuildPlan(tx, ty, 0, wall));
            unit.updateBuilding(true);
            Log.info("[BotClient] queued a copper-wall build plan at tile (@, @)", tx, ty);
        }

        Call.clientSnapshot(
            lastSent++, unit.id, false,
            unit.x, unit.y, unit.x, unit.y,
            moveAngle * 57.3f, 0f,
            0f, 0f, null,
            false, false, false, true,
            null, 0, unit.plans,
            unit.x, unit.y, 300f, 300f
        );
    }
}
