#target illustrator
(function () {
    var destination = new File($.fileName).parent.fsName + "/images";
    var logFile = new File(new File($.fileName).parent.fsName + "/fig1_status.txt");
    var width = 1320;
    var height = 430; // Original: 647; preserve width and all type sizes.
    var scale = 183 * 72 / 25.4 / width;
    var ink = "#232628";
    var sub = "#4A4E50";
    var lineGray = "#8C9192";
    var guide = "#C6C9C9";
    var outage = "#9A4829";
    var white = "#FFFFFF";
    var doc;
    var fonts;
    var textBounds = [];

    function log(message) {
        logFile.encoding = "UTF-8";
        if (logFile.open("a")) {
            logFile.writeln(message);
            logFile.close();
        }
    }
    function rgb(hex) {
        var result = new RGBColor();
        result.red = parseInt(hex.substr(1, 2), 16);
        result.green = parseInt(hex.substr(3, 2), 16);
        result.blue = parseInt(hex.substr(5, 2), 16);
        return result;
    }
    function xy(x, y) {
        return [x * scale, (height - y) * scale];
    }
    function layer(name) {
        var result = doc.layers.add();
        result.name = name;
        return result;
    }
    function group(parent, name) {
        var result = parent.groupItems.add();
        result.name = name;
        return result;
    }
    function path(parent, points, color, weight, dash, fill) {
        var item = parent.pathItems.add();
        var anchors = [];
        for (var i = 0; i < points.length; i++) {
            anchors.push(xy(points[i][0], points[i][1]));
        }
        item.setEntirePath(anchors);
        item.closed = !!fill;
        item.filled = !!fill;
        if (fill) item.fillColor = rgb(fill);
        item.stroked = !!color;
        if (color) {
            item.strokeColor = rgb(color);
            item.strokeWidth = weight * scale;
            item.strokeCap = StrokeCap.BUTTENDCAP;
            item.strokeJoin = StrokeJoin.ROUNDENDJOIN;
            if (dash) item.strokeDashes = [dash[0] * scale, dash[1] * scale];
        }
        return item;
    }
    function line(parent, x1, y1, x2, y2, color, weight, dash) {
        return path(parent, [[x1,y1],[x2,y2]], color, weight, dash);
    }
    function dot(parent, x, y, r, fill, stroke, weight) {
        var item = parent.pathItems.ellipse((height-y+r)*scale, (x-r)*scale, 2*r*scale, 2*r*scale);
        item.filled = true;
        item.fillColor = rgb(fill);
        item.stroked = !!stroke;
        if (stroke) {
            item.strokeColor = rgb(stroke);
            item.strokeWidth = weight * scale;
        }
    }
    function label(parent, x, y, parts, size, face, color, align) {
        var frame = doc.textFrames.pointText(xy(x, y));
        frame.move(parent, ElementPlacement.PLACEATBEGINNING);
        var rich = typeof parts !== "string";
        frame.contents = rich ? parts[0] : parts;
        frame.name = frame.contents;
        var attributes = frame.textRange.characterAttributes;
        attributes.textFont = fonts[face || "body"];
        attributes.size = size * scale;
        attributes.fillColor = rgb(color || ink);
        if (rich) {
            for (var i = 0; i < parts[1].length; i++) {
                var run = parts[1][i];
                for (var j = run[0]; j < run[1]; j++) {
                    var charStyle = frame.characters[j].characterAttributes;
                    charStyle.textFont = fonts[run[2]];
                    if (run[3]) {
                        charStyle.size = size * scale * 0.71;
                        charStyle.baselineShift = -size * scale * 0.17;
                    }
                }
            }
        }
        if (align) {
            var bounds = frame.geometricBounds;
            var anchor = align === "center" ? (bounds[0] + bounds[2]) / 2 : bounds[2];
            frame.translate(x*scale - anchor, 0);
        }
        textBounds.push(frame);
        return frame;
    }
    function withMath(plain, math, subscriptStart) {
        var runs = [[plain.length, plain.length + math.length, "math"]];
        if (subscriptStart !== undefined) {
            runs.push([plain.length + subscriptStart, plain.length + math.length, "math", true]);
        }
        return [plain + math, runs];
    }
    function auditText() {
        var collisions = [];
        var outlines = [];
        for (var index = 0; index < textBounds.length; index++) {
            var duplicate = textBounds[index].duplicate();
            var outline = duplicate.createOutline();
            outlines.push(outline.geometricBounds);
            outline.remove();
        }
        for (var i = 0; i < textBounds.length; i++) {
            var one = textBounds[i];
            var a = outlines[i];
            if (a[0] < 0 || a[2] > width*scale || a[1] > height*scale || a[3] < 0) {
                collisions.push("Out of board: " + one.contents);
            }
            for (var j = i+1; j < textBounds.length; j++) {
                var two = textBounds[j];
                var b = outlines[j];
                var x = Math.min(a[2], b[2]) - Math.max(a[0], b[0]);
                var y = Math.min(a[1], b[1]) - Math.max(a[3], b[3]);
                if (x > 0.6 && y > 1.25) collisions.push(one.contents + " / " + two.contents);
            }
        }
        if (collisions.length) throw new Error(collisions.join(" | "));
    }
    function heading(parent, x, y, letter, title) {
        label(parent, x, y, "(" + letter + ")", 28.0, "bold");
        label(parent, x+52, y, title, 28.0, "bold");
    }
    function outline(parent, coords, weight) {
        return path(parent, coords, ink, weight || 2.05);
    }
    function box(parent, x1, y1, x2, y2, fill) {
        path(parent, [[x1,y1],[x2,y1],[x2,y2],[x1,y2]], null, 0, null, fill);
    }
    function arrow(parent, x1, y, x2) {
        outline(parent, [[x1,y],[x2,y]], 1.55);
        outline(parent, [[x2-8,y-4],[x2,y],[x2-8,y+4]], 1.55);
    }
    function radial(cx, cy, radius, angle) {
        return [cx + radius * Math.cos(angle), cy + radius * Math.sin(angle)];
    }
    function gauge(parent, cx, cy) {
        var rim = [];
        for (var step = 0; step <= 24; step++) {
            var angle = (1 + step/24) * Math.PI;
            rim.push(radial(cx, cy, 17, angle));
        }
        rim.push(rim[0]);
        outline(parent, rim);
        for (var tick = 0; tick < 3; tick++) {
            var angle = (1.18 + tick * 0.32) * Math.PI;
            outline(parent, [radial(cx,cy,17,angle),radial(cx,cy,13.5,angle)], 1.7);
        }
        outline(parent, [[cx,cy-3],[cx+8,cy-11]], 2.1);
        dot(parent, cx, cy-3, 2.35, ink);
    }
    function clock(parent, cx, cy) {
        dot(parent, cx, cy, 16, white, ink, 2.05);
        for (var tick = 0; tick < 4; tick++) {
            var angle = tick * Math.PI / 2;
            outline(parent, [radial(cx,cy,13,angle),radial(cx,cy,11,angle)], 1.65);
        }
        outline(parent, [[cx,cy-9],[cx,cy],[cx+6,cy-3]], 2.05);
        dot(parent, cx, cy, 1.9, ink);
    }
    function documentIcon(parent, cx, cy) {
        outline(parent, [[cx-12,cy-16],[cx+4,cy-16],[cx+13,cy-7],[cx+13,cy+17],[cx-12,cy+17],[cx-12,cy-16]]);
        outline(parent, [[cx+4,cy-16],[cx+4,cy-7],[cx+13,cy-7]]);
        for (var row = 0; row < 3; row++) {
            line(parent, cx-7, cy+row*5-1, cx+7, cy+row*5-1, ink, 1.8);
        }
    }
    function candidateIcon(parent,cx,cy) {
        outline(parent, [[cx-13,cy],[cx+13,cy]]);
        outline(parent, [[cx-5,cy],[cx+4,cy-12],[cx+13,cy-12]]);
        outline(parent, [[cx-5,cy],[cx+4,cy+12],[cx+13,cy+12]]);
        dot(parent, cx-13, cy, 2.1, white, ink, 1.8);
        dot(parent, cx+13, cy-12, 2.1, white, ink, 1.8);
        dot(parent, cx+13, cy, 2.1, white, ink, 1.8);
        dot(parent, cx+13, cy+12, 2.1, white, ink, 1.8);
    }
    function square(parent, x, y, edge, fill) {
        var r = edge / 2;
        box(parent, x-r, y-r, x+r, y+r, fill);
    }
    function branches(parent, start, end, reveal, y) {
        line(parent, start, y, reveal, y, ink, 3.15);
        path(parent, [[reveal,y],[reveal+19,y-18],[end,y-18]], ink, 2.8);
        path(parent, [[reveal,y],[reveal+19,y+18],[end,y+18]], outage, 2.8, [8,4.4]);
        dot(parent, reveal, y, 5.3, white, ink, 2.05);
        dot(parent, end, y-18, 3.35, ink);
        square(parent, end, y+18, 6.5, outage);
    }
    function options(prefix, variable, first, second, nested) {
        var letter = prefix.length;
        var right = letter + variable.length + first.length + 7;
        var runs = [[letter,letter+variable.length,"math"],
                    [letter+variable.length+3,letter+variable.length+3+first.length,"math"],
                    [right,right+second.length,"math"]];
        if (nested) runs.push([right+1,right+2,"math",true]);
        return [prefix + variable + " = " + first + " or " + second, runs];
    }
    function policy(parent, x, y, eventSet, timing) {
        var notation = "\u03c0"+eventSet+", "+timing;
        var size = 29;
        var frame = label(parent, x, y, withMath("", notation, 1), size, "math", ink, "center");
        if (eventSet === "Si") {
            var nested = frame.characters[2].characterAttributes;
            nested.size = size * scale * 0.53;
            nested.baselineShift = -size * scale * 0.26;
        }
    }
    function build() {
        log("Running Illustrator " + app.version);
        var out = new Folder(destination);
        if (!out.exists && !out.create()) throw new Error("Could not create output folder.");
        fonts = {
            body: app.textFonts.getByName("TimesNewRomanPSMT"),
            bold: app.textFonts.getByName("TimesNewRomanPS-BoldMT"),
            math: app.textFonts.getByName("TimesNewRomanPS-ItalicMT"),
            roman: app.textFonts.getByName("TimesNewRomanPSMT")
        };
        doc = app.documents.add(DocumentColorSpace.RGB, width*scale, height*scale);
        doc.artboards[0].name = "Outage information and dispatch";
        var paper = doc.layers[0];
        paper.name = "White background";
        box(paper, 0, 0, width, height, white);
        paper.locked = true;

        var a = layer("a  Outage information timing");

        var legend = group(a,"Outage scenarios");
        line(legend, 901, 34, 939, 34, ink, 2.8);
        dot(legend, 939, 34, 3.35, ink);
        label(legend, 952, 41, "Normal all day", 22, "body");
        line(legend, 1103, 34, 1141, 34, outage, 2.8, [8,4.4]);
        square(legend, 1141, 34, 6.5, outage);
        label(legend, 1154, 41, "Evening outage", 22, "body");

        legend.translate(0, 11*scale);

        var t0 = 293;
        var t24 = 1258;
        var unit = (t24-t0)/24;
        var t2 = t0+2*unit;
        var t8 = t0+8*unit;
        var t18 = t0+18*unit;
        var t22 = t0+22*unit;
        var canvas = group(a,"Time windows");
        box(canvas, t0, 40, t8, 131, "#F0F0EB");
        label(canvas, (t0+t8)/2, 30, "Off-peak purchase window", 22, "body", sub, "center");
        line(canvas, t2, 40, t2, 182, guide, 1.1, [2.5,4.8]);
        line(canvas, t18, 40, t18, 182, guide, 1.1, [2.5,4.8]);

        var h = group(a,"Hourly observation");
        gauge(h, 44, 136);
        label(h, 76, 133, withMath("Hourly observation  ", "H"), 22, "body");
        branches(h, t0, t24, t18, 126);

        h.translate(0, 64*scale);

        var r = group(a,"Early disclosure");
        clock(r, 44, 201);
        label(r, 76, 208, withMath("Early disclosure  ", "R"), 22, "body");
        branches(r, t0, t24, t2, 201);

        r.translate(0, 89*scale);

        var status = group(a,"Actual availability in outage scenario");
        label(status, 25, 270, "Turbine status (outage case)", 20.3, "body");
        box(status, t0, 245, t18, 277, "#ECEEE8");
        box(status, t18, 245, t22, 277, "#F0E0D6");
        box(status, t22, 245, t24, 277, "#ECEEE8");
        line(status, t18, 245, t18, 277, lineGray, 1);
        line(status, t22, 245, t22, 277, lineGray, 1);
        label(status, (t0+t18)/2, 269, "Available", 19, "body", sub, "center");
        label(status, (t18+t22)/2, 269, "Offline", 19, "body", outage, "center");
        label(status, (t22+t24)/2, 269, "Available", 19, "body", sub, "center");

        status.translate(0, 102*scale);

        var axis = group(a,"24-hour axis");
        line(axis, t0, 290, t24, 290, ink, 1.15);
        var ticks = [[t0,"00:00"],[t2,"02:00"],[t8,"08:00"],[t18,"18:00"],[t22,"22:00"],[t24,"24:00"]];
        for (var tick = 0; tick < ticks.length; tick++) {
            line(axis, ticks[tick][0], 290, ticks[tick][0], 297, ink, 1.15);
            label(axis, ticks[tick][0], 316, ticks[tick][1], 23, "body", ink, "center");
        }

        axis.translate(0, 105*scale);

        var b = layer("b  Operating notice and dispatch policy");

        var screening = group(b,"Screening input and output");
        documentIcon(screening, 43, 461);
        label(screening, 72, 448, withMath("Operating notice  ", "zi", 1), 22.3, "body");
        label(screening, 72, 482, withMath("Event catalog  ", "\u03a9"), 22.3, "body");
        label(screening, 344, 446, "LLM screening", 21.2, "body", ink, "center");
        arrow(screening, 252, 462, 435);
        candidateIcon(screening, 463, 462);
        label(screening, 487, 470, withMath("Candidate set  ", "Si", 1), 22.3, "body");

        screening.translate(0, 203*scale);

        var dispatch = group(b,"Dispatch inputs and policy");
        label(dispatch, 25, 556, options("Event set  ", "S", "\u03a9", "Si", true), 22.3, "body");
        label(dispatch, 25, 590, options("Timing  ", "F", "H", "R"), 22.3, "body");
        label(dispatch, 341, 551, "Multistage robust dispatch", 20.7, "body", ink, "center");
        arrow(dispatch, 230, 568, 452);
        label(dispatch, 473, 577, withMath("Dispatch policy  ", "\u03c0S, F", 1), 21.4, "body");

        dispatch.translate(0, 225*scale);

        var c = layer("c  Policy comparison");

        var matrix = group(c,"Policy and notice-value matrix");
        var left = 674;
        var right = 1290;
        var set = 682;
        var hourly = 994;
        var early = 1191;
        line(matrix, left, 229, right, 229, ink, 1.6);
        line(matrix, left, 270, right, 270, lineGray, 0.95);
        line(matrix, left, 344, right, 344, lineGray, 0.95);
        line(matrix, left, 385, right, 385, ink, 1.6);
        label(matrix, set, 258, "Event set", 22.3, "body");
        label(matrix, hourly, 258, withMath("Hourly observation  ", "H"), 22.0, "body", ink, "center");
        label(matrix, early, 258, withMath("Early disclosure  ", "R"), 22.0, "body", ink, "center");
        label(matrix, set, 296, withMath("No notice  ", "\u03a9"), 22.3, "body");
        label(matrix, set, 329, withMath("With notice  ", "Si", 1), 22.3, "body");
        policy(matrix, hourly, 296, "\u03a9", "H");
        policy(matrix, early, 296, "\u03a9", "R");
        policy(matrix, hourly, 329, "Si", "H");
        policy(matrix, early, 329, "Si", "R");
        label(matrix, set, 372, "Value of notice", 22.3, "body");
        label(matrix, hourly, 372, withMath("", "VH", 1), 28, "math", ink, "center");
        label(matrix, early, 372, withMath("", "VR", 1), 28, "math", ink, "center");
        var effect = group(c,"Timing effect");
        label(effect, set, 419, "Timing effect", 23, "body");
        label(effect, 823, 419, ["\u0394V = VH \u2212 VR", [[3,4,"roman"],[6,7,"math",true],[8,9,"roman"],[11,12,"math",true]]], 27, "math");

        app.redraw();
        auditText();
        log("Artboard: 183 mm wide; " + (183*height/width) + " mm high.");
        log("Text frames " + doc.textFrames.length + "; vector paths " + doc.pathItems.length +
            "; raster items " + doc.rasterItems.length + "; placed items " + doc.placedItems.length);
        if (doc.rasterItems.length || doc.placedItems.length) throw new Error("Non-vector artwork found.");
        var base = out.fsName + "/fig1";
        var aiFile = new File(base + ".ai");
        var ai = new IllustratorSaveOptions();
        ai.pdfCompatible = true;
        ai.embedICCProfile = true;
        doc.saveAs(aiFile, ai);
        var png = new ExportOptionsPNG24();
        png.antiAliasing = true;
        png.transparency = false;
        png.artBoardClipping = true;
        png.horizontalScale = 833.333333;
        png.verticalScale = 833.333333;
        doc.exportFile(new File(base + ".png"), ExportType.PNG24, png);
        var pdf = new PDFSaveOptions();
        pdf.compatibility = PDFCompatibility.ACROBAT7;
        pdf.preserveEditability = false;
        doc.saveAs(new File(base + ".pdf"), pdf);
        doc.close(SaveOptions.DONOTSAVECHANGES);
        doc = app.open(aiFile);
        if (doc.textFrames.length !== textBounds.length || doc.rasterItems.length || doc.placedItems.length) {
            throw new Error("Native source verification failed.");
        }
        doc.close(SaveOptions.DONOTSAVECHANGES);
        log("COMPLETE: AI, PNG, PDF exported. Native AI reopened and verified successfully, then closed.");
    }

    var priorInteraction = app.userInteractionLevel;
    try {
        app.userInteractionLevel = UserInteractionLevel.DONTDISPLAYALERTS;
        build();
    } catch (error) {
        log("ERROR line " + error.line + ": " + error.message);
        if (doc && !doc.saved) doc.close(SaveOptions.DONOTSAVECHANGES);
    } finally {
        app.userInteractionLevel = priorInteraction;
    }
}());
