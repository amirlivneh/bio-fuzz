import java.io.BufferedReader;
import java.io.InputStreamReader;
import java.io.OutputStream;
import java.io.PrintStream;
import java.io.PrintWriter;
import java.io.StringWriter;
import java.nio.charset.StandardCharsets;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashSet;
import java.util.List;
import java.util.Set;
import org.pharmgkb.pharmcat.BatchPharmCAT;
import org.pharmgkb.pharmcat.Env;
import org.pharmgkb.pharmcat.Pipeline;
import org.pharmgkb.pharmcat.VcfFile;
import org.pharmgkb.pharmcat.reporter.model.PrescribingGuidanceSource;
import org.pharmgkb.pharmcat.stats.CalcAlleleFrequencies;
import org.pharmgkb.pharmcat.stats.MergeCalls;

/**
 * Runs PharmCAT many times in one process, because starting it takes seconds and one sample takes milliseconds.
 *
 * <p>Each line of standard input is a command line of pharmcat.jar, with tabs between its parts. The options are read like
 * PharmCAT.main does, and all runs share one Env like in BatchPharmCAT. The answer is "ok", or "error" and the stack trace with its
 * line ends written as \n. A line that starts with the name of another program of the jar runs its main method. An option that is not listed here is an error, so that a harness cannot use it without effect.
 */
public class Server {
  public static void main(String[] args) throws Exception {
    PrintStream answers = System.out;
    PrintStream nowhere = new PrintStream(OutputStream.nullOutputStream());
    System.setOut(nowhere);
    System.setErr(nowhere);
    Env env = new Env();
    answers.println("ready");
    answers.flush();
    BufferedReader in = new BufferedReader(new InputStreamReader(System.in, StandardCharsets.UTF_8));
    for (String line = in.readLine(); line != null; line = in.readLine()) {
      try {
        run(env, line.split("\t"));
        answers.println("ok");
      } catch (Throwable ex) {
        StringWriter text = new StringWriter();
        ex.printStackTrace(new PrintWriter(text));
        answers.println("error" + text.toString().replace("\\", "\\\\").replace("\r", "").replace("\n", "\\n"));
      }
      answers.flush();
    }
  }

  private static void run(Env env, String[] args) throws Exception {
    String[] rest = Arrays.copyOfRange(args, 1, args.length);
    switch (args[0]) {
      case "BatchPharmCAT" -> BatchPharmCAT.main(rest);
      case "stats.MergeCalls" -> MergeCalls.main(rest);
      case "stats.CalcAlleleFrequencies" -> CalcAlleleFrequencies.main(rest);
      default -> pharmcat(env, args);
    }
  }

  private static void pharmcat(Env env, String[] args) throws Exception {
    Set<String> flags = new HashSet<>();
    Path vcf = null, phenotyperInput = null, reporterInput = null, output = null;
    String sample = null, base = null;
    List<Path> outsideCalls = new ArrayList<>();
    List<PrescribingGuidanceSource> sources = null;
    boolean combinations = false, cyp2d6 = false;
    for (int i = 0; i < args.length; i++) {
      switch (args[i]) {
        case "-vcf" -> vcf = Path.of(args[++i]);
        case "-s" -> sample = args[++i];
        case "-pi" -> phenotyperInput = Path.of(args[++i]);
        case "-po" -> outsideCalls.add(Path.of(args[++i]));
        case "-ri" -> reporterInput = Path.of(args[++i]);
        case "-o" -> output = Path.of(args[++i]);
        case "-bf" -> base = args[++i];
        case "-rs" -> {
          sources = new ArrayList<>();
          for (String s : args[++i].split(",")) {
            switch (s) {
              case "CPIC" -> sources.add(PrescribingGuidanceSource.CPIC_GUIDELINE);
              case "DPWG" -> sources.add(PrescribingGuidanceSource.DPWG_GUIDELINE);
              case "FDA" -> sources.addAll(List.of(PrescribingGuidanceSource.FDA_LABEL, PrescribingGuidanceSource.FDA_ASSOC));
              default -> throw new IllegalArgumentException("Server: unknown source " + s);
            }
          }
        }
        case "-research" -> {
          for (String s : args[++i].split(",")) {
            switch (s) {
              case "combinations" -> combinations = true;
              case "cyp2d6" -> cyp2d6 = true;
              default -> throw new IllegalArgumentException("Server: unknown research mode " + s);
            }
          }
        }
        case "-matcher", "-ma", "-phenotyper", "-reporter", "-reporterJson", "-reporterHtml", "-reporterCallsOnlyTsv" -> flags.add(args[i]);
        default -> throw new IllegalArgumentException("Server: unknown option " + args[i]);
      }
    }
    boolean all = !flags.contains("-matcher") && !flags.contains("-phenotyper") && !flags.contains("-reporter");
    boolean html = flags.contains("-reporterHtml") || !(flags.contains("-reporterJson") || flags.contains("-reporterCallsOnlyTsv"));
    new Pipeline(env, all || flags.contains("-matcher"), vcf == null ? null : new VcfFile(vcf), sample, true,
        !flags.contains("-ma"), cyp2d6, combinations, false,
        all || flags.contains("-phenotyper"), phenotyperInput, outsideCalls,
        all || flags.contains("-reporter"), reporterInput, null, sources, true,
        flags.contains("-reporterJson"), html, flags.contains("-reporterCallsOnlyTsv"),
        output, base, false, Pipeline.Mode.CLI, null, false, null).call();
  }
}
