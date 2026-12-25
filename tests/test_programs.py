"""Short programs and exactly what QUBASIC prints for them.

Each entry is a program's source and its output (ERROR where the program stops
with one), with the answers typed to its INPUT statements when it has any.
"""

import unittest

from conftest import InTempDir

from qubasic_core import api

ERROR = object()

PROGRAMS = {
    # Case, type suffixes, dots and built-in constants used as variables.
    'names': [
        ('Total = 5\nPRINT total', ' 5 \n'),
        ('FOR I = 1 TO 2\nPRINT i;\nNEXT i\nPRINT', ' 1  2 \n'),
        ('DIM Grid(3)\nGRID(2) = 7\nPRINT grid(2)', ' 7 \n'),
        ('Name$ = "Bob"\nPRINT NAME$', 'Bob\n'),
        ('CONST Limit = 9\nPRINT LIMIT', ' 9 \n'),
        ('Add 2, 3\nSUB ADD (A, b)\nPRINT a + B\nEND SUB', ' 5 \n'),
        ('PRINT sq(4)\nFUNCTION SQ (X)\nsq = x * x\nEND FUNCTION', ' 16 \n'),
        ('DIM SHARED Count\ncount = 3\nShow\nSUB Show\nPRINT COUNT\nEND SUB', ' 3 \n'),
        ('x = 1\nShow\nSUB show\nSHARED X\nPRINT x\nEND SUB', ' 1 \n'),
        ('Tick\nTick\nSUB Tick\nSTATIC N\nn = n + 1\nPRINT N;\nEND SUB', ' 1  2 '),
        ('TYPE Pt\nX AS INTEGER\nEND TYPE\nDIM P AS PT\np.x = 4\nPRINT P.X', ' 4 \n'),
        ('INPUT Age\nPRINT age', ' 30 \n', ['30']),
        ('READ A, B\nPRINT a; b\nDATA 1, 2', ' 1  2 \n'),
        ('a = 1: a% = 2: a$ = "s": a# = 3: a& = 4\nPRINT a; a%; a$; a#; a&', ' 1  2 s 3  4 \n'),
        ('x! = 5\nPRINT x', ' 5 \n'),
        ('DEFINT A-Z\nk = 7\nPRINT k%', ' 7 \n'),
        ('high.score = 10\nPRINT high.score', ' 10 \n'),
        ('SWAP a, b', ''),
        ('a = 1: B = 2\nSWAP A, b\nPRINT a; b', ' 2  1 \n'),
        ('pi = 3\nPRINT pi', ' 3 \n'),
        ('PI = 4 * ATN(1)\nPRINT PI', ' 3.141593 \n'),
        ('e = e + 1\nPRINT e', ' 1 \n'),
        ('FOR e = 1 TO 2: PRINT e;: NEXT\nPRINT', ' 1  2 \n'),
        ('CONST PI = 3.14159265\nPRINT PI', ' 3.14159265 \n'),
        ('GOSUB draw.it\nEND\ndraw.it:\nPRINT "drawn"\nRETURN', 'drawn\n'),
        ('Show.It 3\nPRINT Twice.Of(4)\nSUB Show.It (n)\nPRINT n * 2\nEND SUB\nFUNCTION Twice.Of (n)\n'
         'Twice.Of = n * 2\nEND FUNCTION', ' 6 \n 8 \n'),
        ('DIM top.left(3)\nFOR k.i = 1 TO 3: top.left(k.i) = k.i * k.i: NEXT k.i\nPRINT top.left(3)', ' 9 \n'),
        ('CONST red = 12\nSCREEN 12\nCOLOR red\nPSET (1, 1)\na = POINT(1, 1)\nSCREEN 0\nPRINT a', ' 12 \n'),
    ],
    # The truth values -1 and 0, NOT, and AND, OR, XOR, EQV and IMP on the bits of integers.
    'logic': [
        ('PRINT NOT 5; NOT 0; NOT 1; NOT -1', ' 0 -1  0  0 \n'),
        ('done = 1\nIF NOT done THEN PRINT "on" ELSE PRINT "stop"', 'stop\n'),
        ('PRINT 13 AND NOT 7; 13 AND NOT 0', ' 0  13 \n'),
        ('PRINT 5 > 3; 5 < 3', '-1  0 \n'),
        ('PRINT 5 AND 3; 5 OR 3; 5 XOR 3; 5 EQV 3; 5 IMP 3', ' 1  7  6 -7 -5 \n'),
        ('IF 2 AND 1 THEN PRINT "y" ELSE PRINT "n"', 'n\n'),
        ('PRINT (1 = 1) + (2 = 2)', '-2 \n'),
        ('PRINT 3 => 2; 2 =< 1', '-1  0 \n'),
    ],
    # Literals, types, rounding, operators and how PRINT shows numbers.
    'numbers': [
        ('PRINT &HFFFF; &H7FFF; &H8000; &HFFFF&', ' 65535  32767  32768  65535 \n'),
        ('m% = &HFF00\nPRINT m%', ERROR),
        ('m& = &HFF00\nPRINT m&', ' 65280 \n'),
        ('x& = 100000&\nPRINT x&', ' 100000 \n'),
        ('PRINT 5%; 7&; 2.5!; 1#', ' 5  7  2.5  1 \n'),
        ('PRINT 1 / 3', ' .3333333 \n'),
        ('PRINT 1# / 3', ' .3333333333333333 \n'),
        ('x# = 1# / 3#\nPRINT x#', ' .3333333333333333 \n'),
        ('DEFDBL A-Z\nx = 2 / 3#\nPRINT x', ' .6666666666666666 \n'),
        ('PRINT 1234567.89', ' 1234567.89 \n'),
        ('PRINT 123456789', ' 123456789 \n'),
        ('PRINT 1D20; 1E20', ' 1D+20  1E+20 \n'),
        ('PRINT 4 * ATN(1#)', ' 3.141592653589793 \n'),
        ('PRINT CDBL(1) / 3; CSNG(1# / 3)', ' .3333333333333333  .3333333 \n'),
        ('PRINT SQR(2); SQR(2#)', ' 1.414214  1.414213562373095 \n'),
        ('PRINT 100000; 1000000; 12345678.0', ' 100000  1000000  12345678 \n'),
        ('PRINT .5; -.5; 0; -0', ' .5 -.5  0  0 \n'),
        ('PRINT STR$(1# / 3)', ' .3333333333333333\n'),
        ('PRINT 2 ^ 10; 2 ^ .5; -2 ^ 2', ' 1024  1.414214 -4 \n'),
        ('PRINT 7 \\ 2; -7 \\ 2; 7 MOD 3; -7 MOD 3', ' 3 -3  1 -1 \n'),
        ('PRINT INT(-2.5); FIX(-2.5); CINT(2.5); CINT(3.5)', '-3 -2  2  4 \n'),
        ('PRINT HEX$(255); " "; HEX$(-1); " "; HEX$(65535); " "; OCT$(8)', 'FF FFFFFFFF FFFF 10\n'),
        ('PRINT VAL("12abc"); VAL("&HFF"); VAL(""); VAL("1E3")', ' 12  255  0  1000 \n'),
        ('PRINT ABS(-3); SGN(-2); SGN(0); SGN(5)', ' 3 -1  0  1 \n'),
        ('PRINT 1E-10', ' 1E-10 \n'),
        ('PRINT 16777216!', ' 1.677722E+07 \n'),
        ('x = .1: y = .2\nPRINT x + y', ' .3 \n'),
        ('PRINT .1# + .2#', ' .3 \n'),
        ('RANDOMIZE 7\na = RND\nRANDOMIZE 7\nPRINT a = RND; a >= 0 AND a < 1', '-1 -1 \n'),
        ('a = RND\nPRINT RND(0) = a; RND = a', '-1  0 \n'),
        ('RANDOMIZE 5\na = RND\nRANDOMIZE 5\nPRINT a <> RND OR a = a', '-1 \n'),
        ('PRINT 1 / 3; 2 / 3; 1 / 8', ' .3333333  .6666667  .125 \n'),
        ('PRINT 1 / 30', ' .03333333 \n'),
        ('PRINT .00001; .0000001; .00000001', ' .00001  .0000001  1E-08 \n'),
        ('PRINT .01234567; .0123', ' .01234567  .0123 \n'),
        ('PRINT 1D0 / 3; 1D-10', ' .3333333333333333  .0000000001 \n'),
        ('PRINT 1E10; 123456789; 1234567.8', ' 1E+10  123456789  1234567.8 \n'),
        ('PRINT 5 \\ 2; -5 \\ 2; 5 MOD 3; -5 MOD 3', ' 2 -2  2 -2 \n'),
        ('PRINT 2 ^ 10; 2 ^ .5; 2 ^ -1; -2 ^ 2', ' 1024  1.414214  .5 -4 \n'),
        ('x% = 3.7: PRINT x%', ' 4 \n'),
        ('x% = 40000', ERROR),
        ('PRINT 7 / 2; 7 \\ 2; 7.5 \\ 2', ' 3.5  3  4 \n'),
        ('PRINT SGN(-3); ABS(-4.5); EXP(1); LOG(10)', '-1  4.5  2.718282  2.302585 \n'),
        ('b = 2: c = 2: a = b = c: PRINT a', '-1 \n'),
        ('PRINT 5%; 5&; 5!; 5#', ' 5  5  5  5 \n'),
        ('x% = 1: y& = 2: z# = 3: PRINT LEN(x%); LEN(y&); LEN(z#); LEN(q)', ' 2  4  8  4 \n'),
        ('DIM x AS LONG: x = 70000: PRINT x', ' 70000 \n'),
        ('CONST A = 2, B = A * 3: PRINT B', ' 6 \n'),
        ('PRINT 3 * 4 + 2 ^ 2 / 2 - 1', ' 13 \n'),
        ('x# = 1 / 3#: PRINT x#', ' .3333333333333333 \n'),
        ('PRINT 1234567; 12345678; 1.5E+7', ' 1234567  12345678  1.5E+07 \n'),
        ('PRINT SQR(2) * 100000; SQR(2) * 1E7', ' 141421.4  1.414214E+07 \n'),
        ('S = 0\nPRINT 5 - 1 * NOT (S)', ' 6 \n'),
        ('x = .1 + .2\nIF x = .3 THEN PRINT "equal" ELSE PRINT "apart"', 'equal\n'),
        ('x# = .1# + .2#\nIF x# = .3# THEN PRINT "equal" ELSE PRINT "apart"', 'apart\n'),
        ('DO\nx = x + .1: n = n + 1\nLOOP UNTIL x >= 1\nPRINT n', ' 10 \n'),
        ('IF 16777217 = 16777216 THEN PRINT "equal" ELSE PRINT "apart"', 'apart\n'),
    ],
    # String functions, comparison and assignment.
    'strings': [
        ('PRINT ASC("A"); CHR$(66); ASC(CHR$(219))', ' 65 B 219 \n'),
        ('PRINT CHR$(219); CHR$(196); CHR$(201)', '█─╔\n'),
        ('PRINT STRING$(3, 205)', '═══\n'),
        ('PRINT LEN(STRING$(5, "ab"))', ' 5 \n'),
        ('PRINT LEFT$("hello", 2); RIGHT$("hello", 2); MID$("hello", 2, 3)', 'heloell\n'),
        ('PRINT INSTR("hello", "l"); INSTR(4, "hello", "l"); INSTR("hello", "z"); INSTR("abc", "")',
         ' 3  4  0  1 \n'),
        ('PRINT UCASE$("abC"); LCASE$("ABc")', 'ABCabc\n'),
        ('PRINT "[" + SPACE$(3) + "]"; "[" + LTRIM$("  a ") + "]"; "[" + RTRIM$(" a  ") + "]"', '[   ][a ][ a]\n'),
        ('a$ = "abcdef"\nMID$(a$, 2, 2) = "XYZ"\nPRINT a$', 'aXYdef\n'),
        ('PRINT "a" < "b"; "abc" = "ABC"; "Z" < "a"', '-1  0 -1 \n'),
        ('PRINT STR$(5); STR$(-5)', ' 5-5\n'),
        ('PRINT "say hi', 'say hi\n'),
        ('a$ = "abcdef": MID$(a$, 2, 3) = "XYZ": PRINT a$', 'aXYZef\n'),
        ('a$ = SPACE$(5): RSET a$ = "ab": PRINT "["; a$; "]"', '[   ab]\n'),
        ('a$ = SPACE$(5): LSET a$ = "ab": PRINT "["; a$; "]"', '[ab   ]\n'),
        ('PRINT INSTR("hello", "l"); INSTR(4, "hello", "l"); INSTR("abc", "z")', ' 3  4  0 \n'),
        ('PRINT STRING$(3, 42); STRING$(2, "ab")', '***aa\n'),
        ('PRINT "a" < "b"; "B" < "a"; "ab" > "a"', '-1 -1 -1 \n'),
        ('PRINT STR$(5) + "x"; LEN(STR$(-5))', ' 5x 2 \n'),
        ('PRINT VAL("&HFF"); VAL("3abc"); VAL("x")', ' 255  3  0 \n'),
        ('PRINT "A" + 5', ERROR),
        ('PRINT LEFT$("hello", 2); RIGHT$("hello", 2); MID$("hello", 2, 2); MID$("hello", 4)', 'heloello\n'),
        ('PRINT LTRIM$("  a "); "|"; RTRIM$(" b  "); "|"', 'a | b|\n'),
        ('PRINT "it\'s" \' comment', "it's\n"),
        ('PRINT HEX$(255); OCT$(8)', 'FF10\n'),
        ('PRINT LEN(DATE$); LEN(TIME$)', ' 10  8 \n'),
        ('PRINT CHR$(130) < CHR$(131); "Z" < CHR$(128); CHR$(153) < CHR$(154); CHR$(200) = CHR$(200)',
         '-1 -1 -1 -1 \n'),
        ('PRINT ASC(UCASE$(CHR$(130))); ASC(LCASE$(CHR$(144))); LEN(UCASE$(CHR$(225)))', ' 130  144  1 \n'),
    ],
    # Zones, TAB, SPC, POS, items side by side and PRINT USING.
    'print': [
        ('PRINT 1, 2, 3', ' 1             2             3 \n'),
        ('PRINT "a", "b"', 'a             b\n'),
        ('PRINT 1, 2, 3, 4, 5, 6', ' 1             2             3             4             5 \n 6 \n'),
        ('PRINT "abcdef"; TAB(3); "x"', 'abcdef\n  x\n'),
        ('PRINT TAB(5); "x"; SPC(2); "y"', '    x  y\n'),
        ('PRINT "a";\nPRINT "b"', 'ab\n'),
        ('PRINT "x" 5', 'x 5 \n'),
        ('PRINT\nPRINT "z"', '\nz\n'),
        ('PRINT USING "###.##"; 3.14159; 2.5', '  3.14  2.50\n'),
        ('PRINT USING "& scored ##"; "Al"; 7', 'Al scored  7\n'),
        ('PRINT "abc"; POS(0)', 'abc 4 \n'),
        ('PRINT "abc";: PRINT POS(0)', 'abc 4 \n'),
        ('PRINT "a"; TAB(5); "b"', 'a   b\n'),
        ('PRINT SPC(3); "x"', '   x\n'),
        ('PRINT USING "##.##"; 3.14159', ' 3.14\n'),
        ('PRINT USING "#,###.##"; 1234.5', '1,234.50\n'),
        ('PRINT USING "\\  \\"; "abcdef"', 'abcd\n'),
        ('PRINT USING "!"; "abc"', 'a\n'),
        ('PRINT USING "### "; 1; 2; 3', '  1   2   3 \n'),
        ('PRINT USING "$$##.##"; 5.5', '  $5.50\n'),
        ('PRINT "x",\nPRINT "y"', 'x             y\n'),
        ('PRINT 1;\nPRINT 2', ' 1  2 \n'),
    ],
    # IF, SELECT CASE, loops, EXIT, jumps, CHAIN and RUN.
    'blocks': [
        ('IF 1 THEN PRINT "a ELSE b"', 'a ELSE b\n'),
        ('IF 0 THEN PRINT "x THEN y" ELSE PRINT "ok"', 'ok\n'),
        ('a = 1: b = 0\nIF a THEN IF b THEN PRINT "1" ELSE PRINT "2"', '2\n'),
        ('a = 0: b = 0\nIF a THEN IF b THEN PRINT "1" ELSE PRINT "2"\nPRINT "end"', 'end\n'),
        ('a = 0: b = 1\nIF a THEN IF b THEN PRINT "1" ELSE PRINT "2" ELSE PRINT "3"', '3\n'),
        ('a$ = " THEN "\nIF a$ = " THEN " THEN PRINT "eq"', 'eq\n'),
        ('x = 5\nIF x = 5 THEN\nPRINT "five"\nELSEIF x = 6 THEN\nPRINT "six"\nELSE\nPRINT "other"\nEND IF', 'five\n'),
        ('IF 1 = 1 THEN PRINT "a": PRINT "b" ELSE PRINT "c"', 'a\nb\n'),
        ('IF 0 THEN\nPRINT 1\nEND IF\nPRINT 2', ' 2 \n'),
        ('IF 1 THEN 40\nPRINT "no"\n40 PRINT "yes"', 'yes\n'),
        ('FOR i = 10 TO 1 STEP -4: PRINT i;: NEXT i\nPRINT i', ' 10  6  2 -2 \n'),
        ('FOR i = 1 TO 3: NEXT\nPRINT i', ' 4 \n'),
        ('FOR i% = 1 TO 2.5: PRINT i%;: NEXT\nPRINT', ' 1  2 \n'),
        ('n = 3\nWHILE n > 0\nPRINT n;\nn = n - 1\nWEND\nPRINT', ' 3  2  1 \n'),
        ('DO\nk = k + 1\nIF k = 3 THEN EXIT DO\nLOOP\nPRINT k', ' 3 \n'),
        ('DO UNTIL k = 2: k = k + 1: LOOP\nPRINT k', ' 2 \n'),
        ('FOR a = 1 TO 2: FOR b = 1 TO 2: PRINT a * b;: NEXT b, a\nPRINT', ' 1  2  2  4 \n'),
        ('GO TO 30\nPRINT "no"\n30 PRINT "yes"', 'yes\n'),
        ('GO SUB 100\nPRINT "back"\nEND\n100 PRINT "sub"\nRETURN', 'sub\nback\n'),
        ('ON 1.6 GOTO 10, 20\n10 PRINT "one": END\n20 PRINT "two"', 'two\n'),
        ('n = 2\nON n GOSUB a, b\nEND\na: PRINT "a": RETURN\nb: PRINT "b": RETURN', 'b\n'),
        ('x = 5\nSELECT CASE x\nCASE 1 TO 3\nPRINT "lo"\nCASE IS > 4\nPRINT "hi"\nEND SELECT', 'hi\n'),
        ('a$ = "TO"\nSELECT CASE a$\nCASE "A TO B"\nPRINT 1\nCASE "TO"\nPRINT 2\nEND SELECT', ' 2 \n'),
        ('a = 1: b = 2\nSELECT CASE a\nCASE 1\nSELECT CASE b\nCASE 1: PRINT "x"\nCASE 2: PRINT "y"\nEND SELECT\n'
         'CASE ELSE\nPRINT "z"\nEND SELECT', 'y\n'),
        ('FOR i = 1 TO 6\nSELECT CASE i\nCASE 1, 3: PRINT "a";\nCASE 4 TO 5: PRINT "b";\n'
         'CASE IS > 5: PRINT "c";\nCASE ELSE: PRINT "-";\nEND SELECT\nNEXT\nPRINT', 'a-abbc\n'),
        ('SELECT CASE "Hello"\nCASE "A" TO "M": PRINT 1\nCASE ELSE: PRINT 2\nEND SELECT', ' 1 \n'),
        ('SELECT CASE "A TO B"\nCASE "A TO B": PRINT "hit"\nEND SELECT', 'hit\n'),
        ('SELECT CASE 5\nCASE 1: PRINT "no"\nEND SELECT\nPRINT "end"', 'end\n'),
        ('x = 0: y = 0\nIF x THEN PRINT "a" ELSE IF y THEN PRINT "b" ELSE PRINT "c"', 'c\n'),
        ('x = 2\nIF x = 1 THEN\nPRINT "one"\nELSEIF x = 2 THEN\nPRINT "two"\nELSE\nPRINT "other"\nEND IF', 'two\n'),
        ('x = 2\nIF x = 1 THEN\nPRINT "one"\nELSEIF x = 2 THEN PRINT "two"\nELSE\nPRINT "other"\nEND IF', 'two\n'),
        ('x = 5\nIF x = 1 THEN\nPRINT "one"\nELSE PRINT "other"\nEND IF\nPRINT "end"', 'other\nend\n'),
        ('x = 1\nIF(x=1)THEN PRINT"a"', 'a\n'),
        ('IF 1 THEN PRINT "a": PRINT "b" ELSE PRINT "c"', 'a\nb\n'),
        ('IF 0 THEN PRINT "a": PRINT "b"\nPRINT "c"', 'c\n'),
        ('IF 1 THEN\nIF 0 THEN\nPRINT "a"\nELSE\nPRINT "b"\nEND IF\nELSE\nPRINT "c"\nEND IF', 'b\n'),
        ('a = 2\nIF a = 1 THEN 100 ELSE 200\n100 PRINT "one"\nEND\n200 PRINT "two"', 'two\n'),
        ('FOR i = 5 TO 1: PRINT i: NEXT: PRINT "done"; i', 'done 5 \n'),
        ('FOR i = 1 TO 3: NEXT: PRINT i', ' 4 \n'),
        ('FOR x = 0 TO 1 STEP .25: PRINT x;: NEXT: PRINT', ' 0  .25  .5  .75  1 \n'),
        ('FOR i = 1 TO 3\nFOR j = 1 TO 3\nIF j = 2 THEN EXIT FOR\nPRINT i; j;\nNEXT j\nNEXT i\nPRINT',
         ' 1  1  2  1  3  1 \n'),
        ('FOR i = 1 TO 2: FOR j = 1 TO 2: PRINT i * j;: NEXT j, i\nPRINT', ' 1  2  2  4 \n'),
        ('i = 0\nDO\ni = i + 1\nIF i = 3 THEN EXIT DO\nLOOP UNTIL i = 10\nPRINT i', ' 3 \n'),
        ('DO UNTIL x >= 3\nx = x + 1\nLOOP\nPRINT x', ' 3 \n'),
        ('WHILE x < 2\ny = 0\nWHILE y < 2\ny = y + 1: t = t + 1\nWEND\nx = x + 1\nWEND\nPRINT t', ' 4 \n'),
        ('n = 3\nFOR i = 1 TO n\nn = 10\nPRINT i;\nNEXT\nPRINT', ' 1  2  3 \n'),
        ('GOTO skip\nPRINT "no"\nskip:\nPRINT "yes"', 'yes\n'),
        ('FOR i% = 1 TO 3 STEP 2: PRINT i%;: NEXT i%: PRINT', ' 1  3 \n'),
        ('100 PRINT 1\nPRINT 2\n101 PRINT 3: GOTO 5\nPRINT 4\n5 PRINT 5', ' 1 \n 2 \n 3 \n 5 \n'),
        ('15 PRINT "a"\nON ERROR GOTO 1\nERROR 5\nGOTO 20\n1 PRINT "caught"; ERR\nRESUME NEXT\n20 PRINT "end"',
         'a\ncaught 5 \nend\n'),
        ('CLOSE : PRINT "a"\nCLOSE : PRINT "b"', 'a\nb\n'),
        ('FOR n = 1 TO 6\nPRINT n;\nn = n + 1\nNEXT', ' 1  3  5 '),
        ('FOR n = 1 TO 3\nFOR m = n TO 3\nPRINT m;\nNEXT m, n', ' 1  2  3  2  3  3 '),
        ('FOR i% = 1 TO 2.6: PRINT i%; : NEXT', ' 1  2 '),
        ('FOR x = 0 TO 1 STEP .1: PRINT x; : NEXT', ' 0  .1  .2  .3  .4  .5  .6  .7  .8  .9  1 '),
        ('FOR x = -1 TO 0 STEP .25: PRINT x; : NEXT', '-1 -.75 -.5 -.25  0 '),
        ('FOR x = 0 TO 1 STEP .3: PRINT x; : NEXT', ' 0  .3  .6  .9 '),
        ('FOR x = 0 TO .3 STEP .1: n = n + 1: NEXT\nPRINT n', ' 4 \n'),
        ('FOR x# = 0 TO 1 STEP .1#: n = n + 1: NEXT\nPRINT n', ' 11 \n'),
        ('FOR x = 3 TO 1 STEP -.5: PRINT x; : NEXT\nPRINT x', ' 3  2.5  2  1.5  1  .5 \n'),
        ('OPEN "b.bas" FOR OUTPUT AS #1\nPRINT #1, "COMMON x": PRINT #1, "PRINT x"\nCLOSE\nCOMMON x\nx = 5\n'
         'CHAIN "b.bas"\nPRINT "no"', ' 5 \n'),
        ('OPEN "b.bas" FOR OUTPUT AS #1\nPRINT #1, "PRINT x"\nCLOSE\nx = 5\nRUN "b.bas"\nPRINT "no"', ' 0 \n'),
        ('OPEN "b.bas" FOR OUTPUT AS #1\nPRINT #1, "COMMON n$": PRINT #1, "PRINT #2, 7": PRINT #1, "CLOSE"\n'
         'PRINT #1, "OPEN n$ FOR INPUT AS #1: INPUT #1, a: PRINT a"\nCLOSE\nCOMMON n$\nn$ = "c.txt"\n'
         'OPEN n$ FOR OUTPUT AS #2\nCHAIN "b.bas"', ' 7 \n'),
        ('ON ERROR GOTO h\nCHAIN "gone"\nEND\nh: PRINT ERR\nRESUME NEXT', ' 53 \n'),
    ],
    # DATA, READ and RESTORE.
    'data': [
        ('DIM m(2, 2)\nREAD m(1, 2), m(2, 1)\nPRINT m(1, 2); m(2, 1)\nDATA 5, 6', ' 5  6 \n'),
        ('READ a$, b$\nPRINT a$; "|"; b$\nDATA hello world, "a, b"', 'hello world|a, b\n'),
        ('READ a$\nPRINT a$\nDATA 007', '007\n'),
        ('READ a$, b$\nPRINT a$; b$\nDATA 1.50, 2E3', '1.502E3\n'),
        ('READ a$, b: PRINT a$; b\nDATA hello world, 5', 'hello world 5 \n'),
        ('RESTORE two\nREAD a: PRINT a\nEND\none: DATA 1\ntwo: DATA 2', ' 2 \n'),
        ('READ a$, b$: PRINT a$; b$\nDATA "a,b", c', 'a,bc\n'),
        ('READ a: READ b: PRINT a + b: RESTORE: READ c: PRINT c\nDATA 3, 4', ' 7 \n 3 \n'),
    ],
    # SUB, FUNCTION and DEF FN: arguments, scope, STATIC, SHARED and recursion.
    'procedures': [
        ('DEF FNsq (x) = x * x\nPRINT FNsq(3)', ' 9 \n'),
        ('DEF FNtwo = 2\nPRINT FNtwo * 3', ' 6 \n'),
        ('DEF FNup$ (s$) = UCASE$(s$) + "!"\nPRINT FNup$("hi")', 'HI!\n'),
        ('k = 10\nDEF FNadd (x) = x + k\nk = 20\nPRINT FNadd(1)', ' 21 \n'),
        ('DEF FNmax (a, b)\nIF a > b THEN FNmax = a ELSE FNmax = b\nEND DEF\nPRINT FNmax(3, 9)', ' 9 \n'),
        ('x = 1\nBump x\nPRINT x\nSUB Bump (n)\nn = n + 1\nEND SUB', ' 2 \n'),
        ('x = 1\nBump (x)\nPRINT x\nSUB Bump (n)\nn = n + 1\nEND SUB', ' 1 \n'),
        ('DIM a(3)\na(1) = 5\nShow\nPRINT a(1)\nSUB Show\nDIM a(2)\na(1) = 9\nPRINT a(1)\nEND SUB', ' 9 \n 5 \n'),
        ('DIM a(3)\na(1) = 5\nShow\nSUB Show\nPRINT a(1)\nEND SUB', ERROR),             # neither SHARED nor its own
        ('DIM a(3)\na(1) = 5\nShow\nPRINT a(1)\nSUB Show\nSHARED a()\na(1) = a(1) + 1\nEND SUB', ' 6 \n'),
        ('DIM SHARED a(3)\na(1) = 5\nShow\nPRINT a(1)\nSUB Show\na(1) = a(1) + 1\nEND SUB', ' 6 \n'),
        ('H 5\nSUB H (n)\nPRINT "sub"; n\nEND SUB', 'sub 5 \n'),
        ('PRINT Fact(5)\nFUNCTION Fact (n)\nIF n <= 1 THEN Fact = 1 ELSE Fact = n * Fact(n - 1)\nEND FUNCTION',
         ' 120 \n'),
        ('a$ = "x"\nDup a$\nPRINT a$\nSUB Dup (s$)\ns$ = s$ + s$\nEND SUB', 'xx\n'),
        ('PRINT Greet$("Al")\nFUNCTION Greet$ (n$)\nGreet$ = "Hi " + n$\nEND FUNCTION', 'Hi Al\n'),
        ('Outer\nSUB Outer\nx = 5\nInner\nPRINT x\nEND SUB\nSUB Inner\nx = 9\nEND SUB', ' 5 \n'),
        ('PRINT Two + 1\nFUNCTION Two\nTwo = 2\nEND FUNCTION', ' 3 \n'),
        ('x = 1\ny = Bump(x)\nPRINT x; y\nFUNCTION Bump (n)\nn = n + 1\nBump = n * 10\nEND FUNCTION', ' 2  20 \n'),
        ('x = 1\ny = Bump((x))\nPRINT x; y\nFUNCTION Bump (n)\nn = n + 1\nBump = n * 10\nEND FUNCTION', ' 1  20 \n'),
        ('DIM a(3)\nFill a()\nPRINT a(1); a(3)\nSUB Fill (b())\nFOR i = 1 TO 3: b(i) = i * i: NEXT\nEND SUB',
         ' 1  9 \n'),
        ('DIM a(3)\na(2) = 5\nInc a(2)\nPRINT a(2)\nSUB Inc (n)\nn = n + 1\nEND SUB', ' 6 \n'),
        ('x = 5\nTest\nPRINT x\nSUB Test\nx = 9\nEND SUB', ' 5 \n'),
        ('Tick\nTick\nPRINT\nSUB Tick STATIC\nn = n + 1\nPRINT n;\nEND SUB', ' 1  2 \n'),
        ('Push 3\nPush 4\nSUB Push (v)\nSTATIC a(), n\nDIM a(5)\nn = n + 1\na(n) = v\nPRINT a(1); a(2)\nEND SUB',
         ' 3  0 \n 3  4 \n'),
        ('Push 3\nPush 4\nSUB Push (v)\nSTATIC a(), n\nIF n = 0 THEN REDIM a(5)\nn = n + 1\na(n) = v\n'
         'PRINT a(1); a(2)\nEND SUB', ' 3  0 \n 3  4 \n'),
        ('total = 1\nOuter\nPRINT total\nSUB Outer\nSHARED total\ntotal = total + 1\nInner\nEND SUB\nSUB Inner\n'
         'SHARED total\ntotal = total * 10\nEND SUB', ' 20 \n'),
        ('total = 1\nOuter\nPRINT total\nSUB Outer\ntotal = 50\nInner\nEND SUB\nSUB Inner\nSHARED total\n'
         'total = total * 10\nEND SUB', ' 10 \n'),
        ('DIM SHARED g(3)\nSetIt 2, 7\nPRINT g(2); GetIt(2)\nSUB SetIt (i, v)\ng(i) = v\nEND SUB\n'
         'FUNCTION GetIt (i)\nGetIt = g(i) + 1\nEND FUNCTION', ' 7  8 \n'),
        ('PRINT Fib(10)\nFUNCTION Fib (n)\nIF n < 2 THEN Fib = n: EXIT FUNCTION\nFib = Fib(n - 1) + Fib(n - 2)\n'
         'END FUNCTION', ' 55 \n'),
        ('Test 1\nTest 5\nSUB Test (n)\nIF n > 3 THEN PRINT "big": EXIT SUB\nPRINT "small"\nEND SUB', 'small\nbig\n'),
        ('PRINT Rev$("abc")\nFUNCTION Rev$ (s$)\nFOR i = LEN(s$) TO 1 STEP -1\nr$ = r$ + MID$(s$, i, 1)\nNEXT\n'
         'Rev$ = r$\nEND FUNCTION', 'cba\n'),
        ('TYPE P\nx AS INTEGER\ny AS INTEGER\nEND TYPE\nDIM a AS P\na.x = 1: a.y = 2\nFlip a\nPRINT a.x; a.y\n'
         'SUB Flip (q AS P)\nSWAP q.x, q.y\nEND SUB', ' 2  1 \n'),
        ('TYPE P\nx AS INTEGER\nEND TYPE\nDIM pts(2) AS P\npts(1).x = 3\nMove pts(), 1\nPRINT pts(1).x\n'
         'SUB Move (q() AS P, i)\nq(i).x = q(i).x + 5\nEND SUB', ' 8 \n'),
        ('Test\nSUB Test\nGOSUB 100\nPRINT "back"\nEXIT SUB\n100 PRINT "in"\nRETURN\nEND SUB', 'in\nback\n'),
        ('DIM a(3)\na(1) = 4\nShow\nPRINT a(2)\nSUB Show\nSHARED a()\nPRINT a(1)\na(2) = 9\nEND SUB', ' 4 \n 9 \n'),
        ('CALL Add(2, 3)\nx = 1\nCALL Up(x)\nPRINT x\nSUB Add (a, b)\nPRINT a + b\nEND SUB\nSUB Up (n)\n'
         'n = n + 1\nEND SUB', ' 5 \n 2 \n'),
        ('DECLARE SUB Hi ()\nDECLARE FUNCTION Tw! (x!)\nHi\nPRINT Tw!(4)\nSUB Hi\nPRINT "hi"\nEND SUB\n'
         'FUNCTION Tw! (x!)\nTw! = x! * 2\nEND FUNCTION', 'hi\n 8 \n'),
        ('Show 3.7\nSUB Show (n AS INTEGER)\nPRINT n\nEND SUB', ' 4 \n'),
        ('a$ = "x"\nApp a$\nPRINT a$\nSUB App (s$)\ns$ = s$ + "y"\nEND SUB', 'xy\n'),
        ('DIM a(2)\nInit a()\nPRINT UBOUND(a); a(2)\nSUB Init (v())\nFOR i = LBOUND(v) TO UBOUND(v)\n'
         'v(i) = i * 3\nNEXT\nEND SUB', ' 2  6 \n'),
        ('DIM a(2, 2)\nInit a()\nPRINT a(1, 2); a(2, 1)\nSUB Init (v())\nFOR i = 0 TO 2: FOR j = 0 TO 2\n'
         'v(i, j) = i * 10 + j\nNEXT j, i\nEND SUB', ' 12  21 \n'),
        ('PRINT Larger(3, 9)\nFUNCTION Larger% (a%, b%)\nIF a% > b% THEN\nLarger% = a%\nELSE\nLarger% = b%\n'
         'END IF\nEND FUNCTION', ' 9 \n'),
        ('x = 3\nOuter x\nPRINT x\nSUB Outer (a)\nInner a\na = a + 1\nEND SUB\nSUB Inner (b)\nb = b * 2\nEND SUB',
         ' 7 \n'),
        ('DEF FNsq (x) = x * x\ny = 4\nPRINT FNsq(y) + 1', ' 17 \n'),
        ('n = 10\nDEF FNadd (x) = x + n\nn = 20\nPRINT FNadd(1)', ' 21 \n'),
        ('FOR i = 1 TO 2\nWork i\nNEXT\nPRINT\nSUB Work (k)\nFOR i = 1 TO 2: PRINT k * 10 + i;: NEXT\nEND SUB',
         ' 11  12  21  22 \n'),
        ('DIM a%(2)\na%(2) = 2\nPRINT b(a%)\nFUNCTION b (a%)\nb = a% + 1\nEND FUNCTION', ' 1 \n'),
        ('DECLARE SUB Zap ()\nPRINT 1\nZap', ERROR),
        ('DECLARE SUB Zap ()\nPRINT 1', ' 1 \n'),
    ],
    # Bounds, subscripts, REDIM, ERASE and records.
    'arrays': [
        ('DIM a(2, 3)\na(2, 3) = 7\nPRINT a(2, 3); UBOUND(a, 2)', ' 7  3 \n'),
        ('DIM a(-2 TO 2)\na(-2) = 4\nPRINT a(-2); LBOUND(a)', ' 4 -2 \n'),
        ('a(3) = 5\nPRINT a(3); a(4)', ' 5  0 \n'),
        ('DIM a$(3)\nPRINT "["; a$(1); "]"', '[]\n'),
        ('a = 5\nDIM a(3)\na(1) = 6\nPRINT a; a(1)', ' 5  6 \n'),
        ('OPTION BASE 1\nDIM a(3)\nPRINT LBOUND(a); UBOUND(a)', ' 1  3 \n'),
        ('OPTION BASE 1\nDIM a(4)\nPRINT LBOUND(a); UBOUND(a)', ' 1  4 \n'),
        ('DIM m(1 TO 2, 1 TO 3)\nm(2, 3) = 6\nPRINT m(2, 3); UBOUND(m, 1); UBOUND(m, 2)', ' 6  2  3 \n'),
        ('DIM a(-2 TO 2)\na(-2) = 1: a(0) = 5\nPRINT a(-2); a(0); LBOUND(a)', ' 1  5 -2 \n'),
        ('DIM a(3): a(1) = 5: ERASE a: PRINT a(1)', ' 0 \n'),
        ('DIM a(3): a(4) = 1', ERROR),
        ('DIM a(3): a(1.6) = 7: PRINT a(2)', ' 7 \n'),
        ('DIM n$(2): n$(1) = "x": PRINT n$(1); n$(2); "|"', 'x|\n'),
        ('a$(1) = "p": a$(2) = "q": SWAP a$(1), a$(2): PRINT a$(1); a$(2)', 'qp\n'),
        ('DIM a(5) AS INTEGER: a(1) = 2.6: PRINT a(1)', ' 3 \n'),
        ('n = 4\nREDIM a(n)\na(4) = 1\nREDIM a(6)\nPRINT a(4); UBOUND(a)', ' 0  6 \n'),
        ('TYPE V\nx AS SINGLE\nEND TYPE\nDIM a(2) AS V, b AS V\na(1).x = 2.5\nb = a(1)\na(1).x = 9\n'
         'PRINT b.x; a(1).x', ' 2.5  9 \n'),
        ('TYPE In\nz AS INTEGER\nEND TYPE\nTYPE Ou\nk AS In\nn AS STRING * 3\nEND TYPE\nDIM q AS Ou\n'
         'q.k.z = 4: q.n = "abcdef"\nPRINT q.k.z; q.n; LEN(q)', ' 4 abc 5 \n'),
        ('DIM b(20, 20)\nb(3, 4) = 5\nERASE b\nPRINT b(3, 4)\nb(15, 3) = 1\nPRINT b(15, 3); UBOUND(b)',
         ' 0 \n 1  20 \n'),
        ('REM $DYNAMIC\nDIM b(5)\nb(1) = 3\nERASE b\nDIM b(30)\nPRINT UBOUND(b); b(1)', ' 30  0 \n'),
        ('DIM a$(3)\na$(1) = "x"\nERASE a$\nPRINT "["; a$(1); "]"', '[]\n'),
        ('Make\nPRINT g(4)\nSUB Make\nREDIM SHARED g(5)\ng(4) = 8\nEND SUB', ' 8 \n'),
    ],
    # ON ERROR, ERR, RESUME, and errors and ends inside procedures.
    'errors': [
        ('10 ON ERROR GOTO 40\n20 ERROR 5\n30 END\n40 PRINT ERR; ERL\n50 RESUME NEXT', ' 5  20 \n'),
        ('n = 7\nON ERROR GOTO h\nERROR n\nEND\nh: PRINT ERR\nRESUME NEXT', ' 7 \n'),
        ('ON ERROR GOTO h\nx% = 40000\nPRINT "after"\nEND\nh: PRINT ERR\nRESUME NEXT', ' 6 \nafter\n'),
        ('ON ERROR GOTO h\nPRINT ASC("")\nEND\nh: PRINT ERR', ' 5 \n'),
        ('ON ERROR GOTO h\nIF "a" THEN PRINT 1\nEND\nh: PRINT ERR', ' 13 \n'),
        ('ON ERROR GOTO h\nPRINT 1 / 0\nPRINT "after"\nEND\nh: PRINT "err"; ERR\nRESUME NEXT', 'err 11 \nafter\n'),
        ('ON ERROR GOTO h\nDIM a(2)\na(9) = 1\nEND\nh: PRINT ERR\nRESUME NEXT', ' 9 \n'),
        ('ON ERROR GOTO h\nx = "a"\nEND\nh: PRINT ERR\nRESUME NEXT', ' 13 \n'),
        ('ON ERROR GOTO h\nREAD x\nEND\nh: PRINT ERR\nRESUME NEXT', ' 4 \n'),
        ('ON ERROR GOTO h\nx% = 99999\nEND\nh: PRINT ERR\nRESUME NEXT', ' 6 \n'),
        ('ON ERROR GOTO h\nOPEN "nofile.txt" FOR INPUT AS #1\nEND\nh: PRINT ERR\nRESUME NEXT', ' 53 \n'),
        ('ON ERROR GOTO h\nPRINT SQR(-1)\nEND\nh: PRINT ERR\nRESUME NEXT', ' 5 \n'),
        ('ON ERROR GOTO h\nERROR 77\nEND\nh: PRINT ERR\nRESUME done\ndone: PRINT "ok"', ' 77 \nok\n'),
        ('ON ERROR GOTO h\ny = 0\nx = 1 / y\nPRINT x\nEND\nh: y = 2\nRESUME', ' .5 \n'),
        ('ON ERROR GOTO h\nON ERROR GOTO 0\nPRINT 1 / 0\nEND\nh: PRINT "trapped"\nRESUME NEXT', ERROR),
        ('ON ERROR GOTO h\nn = 5\nTest\nPRINT n; c\nEND\nh: n = n + 1: c = ERR: RESUME NEXT\nSUB Test\nn = 100\n'
         'ERROR 7\nPRINT n\nEND SUB', ' 100 \n 6  7 \n'),
        ('ON ERROR GOTO h\nPRINT Exists("no.txt")\nEND\nh: bad = 1: RESUME NEXT\nFUNCTION Exists (f$)\n'
         'SHARED bad\nbad = 0\nOPEN f$ FOR INPUT AS #1\nIF bad THEN Exists = 0 ELSE Exists = -1\nEND FUNCTION',
         ' 0 \n'),
        ('ON ERROR GOTO h\nx = Half(0)\nPRINT "skipped"\nback: PRINT "back"\nEND\nh: RESUME back\n'
         'FUNCTION Half (n)\nHalf = 1 / n\nPRINT "no"\nEND FUNCTION', 'back\n'),
        ('ON ERROR GOTO h\nTest\nEND\nh: PRINT "at"; ERL: RESUME out\nout: PRINT "out"\nEND\nSUB Test\n'
         '500 ERROR 5\nPRINT "no"\nEND SUB', 'at 500 \nout\n'),
        ('Test\nPRINT "no"\nSUB Test\nPRINT "bye"\nEND\nEND SUB', 'bye\n'),
        ('x = F(1)\nPRINT "no"\nFUNCTION F (n)\nPRINT "bye"\nEND\nEND FUNCTION', 'bye\n'),
        ('PRINT "a"; F(1); "c"\nFUNCTION F (n)\nPRINT "b";\nF = n\nEND FUNCTION', 'ab 1 c\n'),
        ('FOR i = 1 TO 2\nTest\nNEXT\nPRINT "end"\nSUB Test\nFOR j = 1 TO 5\nIF j = 2 THEN EXIT SUB\nPRINT j;\n'
         'NEXT\nEND SUB', ' 1  1 end\n'),
        ('GOSUB a\nPRINT "end"\nEND\na: Test\nRETURN\nSUB Test\nGOSUB b\nb: EXIT SUB\nEND SUB', 'end\n'),
        ('x = 1\nTest\nPRINT x\nSUB Test\nDIM x AS STRING\nx = "s"\nEND SUB', ' 1 \n'),
        ('DEFINT A-Z\nPRINT Mx(3, 9)\nFUNCTION Mx (a, b)\nIF a > b THEN Mx = a ELSE Mx = b\nEND FUNCTION', ' 9 \n'),
        ('TYPE P\nx AS INTEGER\nEND TYPE\nDIM a(2) AS P\na(1).x = 1: a(2).x = 2\nSWAP a(1).x, a(2).x\n'
         'PRINT a(1).x; a(2).x\nSWAP a(1), a(2)\nPRINT a(1).x', ' 2  1 \n 1 \n'),
    ],
    # Sequential, RANDOM and BINARY files, and devices opened as files.
    'files': [
        ('OPEN "t.txt" FOR OUTPUT AS #1\nPRINT #1, "a"; 1, "b"\nWRITE #1, "x,y", 2.5\nCLOSE #1\n'
         'OPEN "t.txt" FOR INPUT AS #1\nLINE INPUT #1, l$\nPRINT l$\nINPUT #1, a$, n\nPRINT a$; n; EOF(1)\nCLOSE',
         'a 1           b\nx,y 2.5 -1 \n'),
        ('TYPE R\nn AS INTEGER\ns AS STRING * 4\nEND TYPE\nDIM a AS R, q AS R\n'
         'OPEN "r.dat" FOR RANDOM AS #1 LEN = LEN(a)\na.n = 5: a.s = "abcdef"\nPUT #1, 1, a\n'
         'a.n = 7: a.s = "zz"\nPUT #1, 2, a\nGET #1, 1, q\nPRINT q.n; q.s; LOF(1)\nCLOSE', ' 5 abcd 12 \n'),
        ('OPEN "b.bin" FOR BINARY AS #1\na$ = CHR$(200) + CHR$(65)\nPUT #1, 1, a$\nb$ = SPACE$(2)\n'
         'GET #1, 1, b$\nPRINT ASC(b$); LOF(1)', ' 200  2 \n'),
        ('OPEN "d.bin" FOR BINARY AS #1\nx# = 1 / 3#\nPUT #1, 1, x#\nGET #1, 1, y#\nPRINT y#; LOF(1)',
         ' .3333333333333333  8 \n'),
        ('OPEN "l.txt" FOR OUTPUT AS #1: FOR i = 1 TO 3: PRINT #1, i: NEXT: CLOSE\n'
         'OPEN "l.txt" FOR INPUT AS #1\nDO WHILE NOT EOF(1): INPUT #1, n: t = t + n: LOOP\nPRINT t', ' 6 \n'),
        ('OPEN "a.txt" FOR OUTPUT AS #1: PRINT #1, "1": CLOSE\n'
         'OPEN "a.txt" FOR APPEND AS #1: PRINT #1, "2": CLOSE\n'
         'OPEN "a.txt" FOR INPUT AS #1: INPUT #1, a, b: PRINT a; b', ' 1  2 \n'),
        ('f = FREEFILE: PRINT f\nOPEN "z.txt" FOR OUTPUT AS #f\nPRINT FREEFILE', ' 1 \n 2 \n'),
        ('OPEN "c.txt" FOR OUTPUT AS #1: PRINT #1, CHR$(219); CHR$(130): CLOSE\n'
         'OPEN "c.txt" FOR INPUT AS #1: LINE INPUT #1, a$\nPRINT ASC(a$); ASC(MID$(a$, 2)); LEN(a$)',
         ' 219  130  2 \n'),
        ('f = FREEFILE\nOPEN "t.dat" FOR BINARY AS f\na% = 77\nPUT f, 1, a%\nGET f, 1, b%\nPRINT b%', ' 77 \n'),
        ('MKDIR "d"\nOPEN "d\\x.txt" FOR OUTPUT AS #1\nPRINT #1, "hi"\nCLOSE\n'
         'OPEN ".\\d\\x.txt" FOR INPUT AS #1\nINPUT #1, a$\nPRINT a$', 'hi\n'),
        ('ON ERROR GOTO h\nOPEN "none\\x.txt" FOR OUTPUT AS #1\nEND\nh: PRINT ERR\nRESUME NEXT', ' 76 \n'),
        ('OPEN "SCRN:" FOR OUTPUT AS #1\nPRINT #1, "hi"; 5', 'hi 5 \n'),
        ('OPEN "KYBD:" FOR INPUT AS #1\nLINE INPUT #1, a$\nINPUT #1, b, c\nPRINT a$; b + c',
         'a, b 5 \n', ['a, b', '2, 3']),
        ('OPEN "NUL" FOR OUTPUT AS #1\nPRINT #1, "gone"\nPRINT EOF(1)', '-1 \n'),
        ('ON ERROR GOTO h\nOPEN "COM1:9600,N,8,1" FOR RANDOM AS #1\nEND\nh: PRINT ERR\nRESUME NEXT', ' 68 \n'),
        ('OPEN "a" FOR OUTPUT AS #1: PRINT #1, 1; -2; 3.5: CLOSE\nOPEN "a" FOR INPUT AS #1\nINPUT #1, a, b, c\n'
         'PRINT a; b; c', ' 1 -2  3.5 \n'),
        ('OPEN "a" FOR OUTPUT AS #1: PRINT #1, 1, 2: CLOSE\nOPEN "a" FOR INPUT AS #1\nINPUT #1, a, b\nPRINT a; b',
         ' 1  2 \n'),
        ('OPEN "a" FOR OUTPUT AS #1: PRINT #1, "a,b,rest of it, all": CLOSE\nOPEN "a" FOR INPUT AS #1\n'
         'INPUT #1, x$, y$\nLINE INPUT #1, r$\nPRINT x$; y$; "["; r$; "]"', 'ab[rest of it, all]\n'),
        ('OPEN "a" FOR OUTPUT AS #1: WRITE #1, "one, two", 3: PRINT #1, "  x y", 7: CLOSE\n'
         'OPEN "a" FOR INPUT AS #1\nINPUT #1, a$, b, c$\nPRINT a$; b; "["; c$; "]"',
         'one, two 3 [x y          7 ]\n'),
        ('OPEN "a" FOR OUTPUT AS #1: PRINT #1, 7: PRINT #1, "": PRINT #1, "8 , 9": CLOSE\n'
         'OPEN "a" FOR INPUT AS #1\nINPUT #1, a, b, c\nPRINT a; b; c; EOF(1)', ' 7  8  9 -1 \n'),
        ('OPEN "a" FOR OUTPUT AS #1: PRINT #1, 1; 2: CLOSE\nOPEN "a" FOR INPUT AS #1\nINPUT #1, a, b, c', ERROR),
        ('OPEN "a" FOR OUTPUT AS #1: PRINT #1, "ab": PRINT #1, "cd": CLOSE\nOPEN "a" FOR INPUT AS #1\n'
         'a$ = INPUT$(LOF(1), #1)\nPRINT LEFT$(a$, 2); LEN(a$) = LOF(1); EOF(1)', 'ab-1 -1 \n'),
        ('OPEN "a" FOR OUTPUT AS #1: PRINT #1, "ab": PRINT #1, "cd": CLOSE\nOPEN "a" FOR BINARY AS #1\n'
         'a$ = SPACE$(LOF(1)): GET #1, , a$\nPRINT LEFT$(a$, 2); SEEK(1) = LOF(1) + 1', 'ab-1 \n'),
        ('OPEN "a" FOR OUTPUT AS #1: PRINT #1, "one": PRINT #1, "two": CLOSE\nOPEN "a" FOR BINARY AS #1\n'
         'LINE INPUT #1, a$\nb$ = INPUT$(2, #1)\nc$ = " ": GET #1, , c$\nPRINT a$; b$; c$; SEEK(1) = LOC(1) + 1',
         'onetwo-1 \n'),
        ('OPEN "a" FOR OUTPUT AS #1: PRINT #1, "ab": CLOSE\nOPEN "a" FOR APPEND AS #1: PRINT #1, "cd": CLOSE\n'
         'OPEN "a" FOR INPUT AS #1\nDO UNTIL EOF(1): LINE INPUT #1, l$: PRINT l$: LOOP', 'ab\ncd\n'),
        ('OPEN "a" FOR OUTPUT AS #1: PRINT #1, "abcdef": CLOSE\nOPEN "a" FOR INPUT AS #1\n'
         'SEEK #1, 3: LINE INPUT #1, l$: PRINT l$; EOF(1); SEEK(1) = LOF(1) + 1', 'cdef-1 -1 \n'),
        ('OPEN "a" FOR OUTPUT AS #1: PRINT #1, "x": CLOSE\nOPEN "a" FOR INPUT AS #1\nPRINT #1, "y"', ERROR),
    ],
    # GET and PUT, patterns, DRAW and pictures in memory.
    'graphics': [
        ('SCREEN 9\na$ = "R5"\nDRAW "BM100,100C4X" + VARPTR$(a$)\nn = 270\nDRAW "TA=" + VARPTR$(n) + "U5"\n'
         'p = POINT(103, 100): q = POINT(109, 100): r = POINT(105, 97)\nSCREEN 0\nPRINT p; q; r', ' 4  4  0 \n'),
        ('SCREEN 2\nDIM box%(1 TO 5)\nLINE (1, 1)-(10, 3), , B\nGET (1, 1)-(10, 3), box%\nSCREEN 0\n'
         'FOR i = 1 TO 5: PRINT box%(i); : NEXT', ' 10  3 -16129  16512 -16129 '),
        ('SCREEN 1\nDIM box%(1 TO 7)\nLINE (1, 1)-(10, 3), , B\nGET (1, 1)-(10, 3), box%\nSCREEN 0\n'
         'FOR i = 1 TO 7: PRINT box%(i); : NEXT', ' 20  3 -1 -16144  12288 -1  240 '),
        ('SCREEN 12\nCOLOR 4\nDIM box%(1 TO 14)\nLINE (1, 1)-(10, 3), , B\nGET (1, 1)-(10, 3), box%\nSCREEN 0\n'
         'FOR i = 1 TO 14: PRINT box%(i); : NEXT', ' 10  3  0  0 -16129  0  0  0  16512  0  0  0 -16129  0 '),
        ('SCREEN 13\nDIM p%(60)\nPSET (0, 0), 9: PSET (1, 0), 3\nGET (0, 0)-(9, 9), p%\nSCREEN 0\n'
         'PRINT p%(0); p%(1); p%(2)', ' 80  10  777 \n'),
        ('SCREEN 13\nDIM p(500)\nPSET (3, 3), 9\nGET (0, 0)-(9, 9), p\nPUT (100, 100), p\na = POINT(103, 103)\n'
         'PUT (100, 100), p\nb = POINT(103, 103)\nSCREEN 0\nPRINT a; b', ' 9  0 \n'),
        ('SCREEN 13\nDIM p%(2)\nFOR i = 0 TO 2: READ p%(i): NEXT\nDATA 16, 1, 1284\nPUT (5, 5), p%, PSET\n'
         'a = POINT(5, 5): b = POINT(6, 5)\nSCREEN 0\nPRINT a; b', ' 4  5 \n'),
        ('SCREEN 13\nDIM p%(40, 1)\nPSET (2, 2), 7\nGET (0, 0)-(3, 3), p%(0, 1)\nCLS\n'
         'PUT (10, 10), p%(0, 1), PSET\na = POINT(12, 12)\nSCREEN 0\nPRINT a; p%(0, 0); p%(0, 1); p%(1, 1)',
         ' 7  0  32  4 \n'),
        ('SCREEN 13\nDIM p%(3)\nGET (0, 0)-(9, 9), p%', ERROR),
        ('SCREEN 13\nDIM p%(30)\nPUT (0, 0), p%', ERROR),
        ('SCREEN 12\nt$ = CHR$(&HC3) + CHR$(&H3C) + CHR$(&HFF) + CHR$(&H3C)\nLINE (80, 80)-(120, 120), 15, B\n'
         'PAINT (100, 100), t$, 15\nFOR x = 96 TO 103: s$ = s$ + STR$(POINT(x, 100)): NEXT\nSCREEN 0\nPRINT s$',
         ' 5 5 14 14 14 14 5 5\n'),
        ('SCREEN 13\nt$ = CHR$(5) + CHR$(14)\nLINE (80, 80)-(120, 120), 15, B\nPAINT (100, 100), t$, 15\n'
         'a = POINT(100, 100): b = POINT(101, 100): c = POINT(100, 101)\nSCREEN 0\nPRINT a; b; c', ' 5  5  14 \n'),
        ('SCREEN 1\nLINE (80, 80)-(120, 120), 3, B\nPAINT (100, 100), CHR$(&H1B), 3\n'
         'FOR x = 100 TO 103: s$ = s$ + STR$(POINT(x, 100)): NEXT\nSCREEN 0\nPRINT s$', ' 0 1 2 3\n'),
        ('SCREEN 9\nCIRCLE (320, 175), 100, 1, 3.1415927# / 180 * 359, 3.1415927# / 180 * 360\nSCREEN 0\n'
         'PRINT "ok"', 'ok\n'),
        ('DIM a%(5)\na%(1) = 258\nDEF SEG = VARSEG(a%(0))\nPRINT PEEK(VARPTR(a%(1))); PEEK(VARPTR(a%(1)) + 1)\n'
         'POKE VARPTR(a%(2)), 7\nPRINT a%(2)', ' 2  1 \n 7 \n'),
        ('DIM a%(5), b%(5)\na%(1) = 258: a%(3) = -7\nDEF SEG = VARSEG(a%(0))\nBSAVE "a.bsv", VARPTR(a%(0)), 12\n'
         'DEF SEG = VARSEG(b%(0))\nBLOAD "a.bsv", VARPTR(b%(0))\nPRINT b%(1); b%(3)', ' 258 -7 \n'),
        ('DIM a#(2)\na#(1) = 1.5\nDEF SEG = VARSEG(a#(0))\nBSAVE "a.bsv", VARPTR(a#(0)), 24\na#(1) = 0\n'
         'BLOAD "a.bsv"\nPRINT a#(1)', ' 1.5 \n'),
    ],
    # INPUT and LINE INPUT.
    'input': [
        ('INPUT "Name"; n$\nPRINT "Hi "; n$', 'Hi Al\n', ['Al']),
        ('INPUT a, b\nPRINT a + b', ' 5 \n', ['2,3']),
    ],
    # Other statements.
    'statements': [
        ('WIDTH 80, 50\nLOCATE 40, 1\nPRINT CSRLIN', ' 40 \n'),
        ('x = 3: y = 4: PRINT SQR(x * x + y * y)', ' 5 \n'),
        ('CLS : PRINT "a"', 'a\n'),
        ('DEFSTR S\ns = "q"\nPRINT s', 'q\n'),
        ("PRINT 1 ' note\nREM x: PRINT 2\nPRINT 3", ' 1 \n 3 \n'),
        ('TYPE A\nn AS INTEGER\ns AS STRING * 3\nEND TYPE\nDIM x(2) AS A\nx(1).n = 5: x(1).s = "abcd"\n'
         'PRINT x(1).n; x(1).s; x(2).n', ' 5 abc 0 \n'),
        ('DIM d AS DOUBLE\nd = 1 / 4\nPRINT d', ' .25 \n'),
        ('PRINT LEN("abc"); LEN(x%); LEN(x&); LEN(x#)', ' 3  2  4  8 \n'),
        ('a$ = "5": PRINT a$ + a$; VAL(a$) + 1', '55 6 \n'),
        ('PRINT TIMER > 0; LEN(DATE$); LEN(TIME$)', '-1  10  8 \n'),
        ('LET x = 1: LET y$ = "b": PRINT x; y$', ' 1 b\n'),
        ('10 PRINT "a"\n20 GOTO 40\n30 PRINT "b"\n40 PRINT "c"', 'a\nc\n'),
        ('PRINT 1;2;"x";3', ' 1  2 x 3 \n'),
        ('PRINT -1; -2.5', '-1 -2.5 \n'),
        ('x = 1\nx = x + 1: x = x * 3: PRINT x', ' 6 \n'),
        ('a = 3: PRINT a; "squared is"; a ^ 2', ' 3 squared is 9 \n'),
        ('DIM a(3) AS INTEGER\na(1) = 2.5: a(2) = 3.5\nPRINT a(1); a(2)', ' 2  4 \n'),
        ('ERASE a\nPRINT "ok"', 'ok\n'),
        ('WRITE "a", 1, 2.5', '"a",1,2.5\n'),
        ('RESTORE\nREAD a\nRESTORE\nREAD b\nPRINT a; b\nDATA 9', ' 9  9 \n'),
        ('DATE$ = "01-02-1990"\nPRINT DATE$', '01-02-1990\n'),
        ('PRINT FRE(0) > 0', '-1 \n'),
        ('a% = 5: b% = 2: PRINT a% / b%; a% \\ b%', ' 2.5  2 \n'),
        ('PRINT 10 / 4 * 4', ' 10 \n'),
        ('IF "abc" = "abc" THEN PRINT "same"', 'same\n'),
        ('DO WHILE x < 3: x = x + 1: LOOP: PRINT x', ' 3 \n'),
        ('x = 10\nDO\nx = x - 3\nLOOP WHILE x > 0\nPRINT x', '-2 \n'),
        ('END\nPRINT 1', ''),
        ('x = 5: CLEAR: PRINT x', ' 0 \n'),
        ('LINE INPUT "Name? ", n$\nPRINT "["; n$; "]"', '[a, b]\n', ['a, b']),
        ('INPUT "Age"; a\nPRINT a + 1', ' 31 \n', ['30']),
        ('INPUT a, b$\nPRINT a; b$', ' 1 xy\n', ['1, xy']),
        ('x = 1 \' set\nREM nothing: PRINT "no"\nPRINT x', ' 1 \n'),
        ('ON 2 GOSUB a, b\nPRINT "end"\nEND\na: PRINT "A": RETURN\nb: PRINT "B": RETURN', 'B\nend\n'),
        ('ON 3 GOTO a, b\nPRINT "fell"\nEND\na: PRINT "A"\nb: PRINT "B"', 'fell\n'),
        ('PRINT "one": PRINT "two" \' x: PRINT "three"', 'one\ntwo\n'),
        ('DEFSTR S\ns = "hi"\nPRINT s; LEN(s)', 'hi 2 \n'),
        ('DEFINT I-K\ni = 2.7\nPRINT i', ' 3 \n'),
        ('x = 10\nx = x - 1: IF x > 7 THEN PRINT x: x = x - 1\nPRINT x', ' 9 \n 8 \n'),
        ('PRINT NOT (3 = 3); (2 > 1) AND (1 > 2)', ' 0  0 \n'),
        ('PRINT PEEK(&HD001) = PEEK(53249)', '-1 \n'),
        ('CONST w = 80\nx = 5\nCLEAR\nPRINT w; x', ' 80  0 \n'),
        ('DIM b(20, 20), n AS INTEGER\nb(15, 3) = 5: n = 4\nCLEAR\nPRINT b(15, 3); n\nn = 2.7\nPRINT n',
         ' 0  0 \n 3 \n'),
        ('TYPE P\nx AS INTEGER\nEND TYPE\nDIM r AS P\nr.x = 5\nCLEAR\nPRINT r.x\nr.x = 3\nPRINT r.x', ' 0 \n 3 \n'),
        ('DIM b(2, 2)\nLOCATE 2 * 1 + 5 - (b(1, 1) > 0), 3 + 4\nPRINT CSRLIN; POS(0)', ' 7  10 \n'),
        ('CONST w = 40\nWIDTH w, 25\nPRINT "ok"', 'ok\n'),
    ],
}


class TestPrograms(InTempDir):

    def check(self, kind):
        for source, want, *answers in PROGRAMS[kind]:
            with self.subTest(source=source):
                r = api.run(source, basic=True, inputs=answers[0] if answers else [])
                if want is ERROR:
                    self.assertTrue(r['errors'], r['output'])
                    continue
                self.assertEqual(r['errors'], [])
                # The echo of what INPUT asked and read comes before the program's own output.
                self.assertEqual(r['output'][-len(want):] if answers and want else r['output'], want)

    def test_names(self):
        self.check('names')

    def test_logic(self):
        self.check('logic')

    def test_numbers(self):
        self.check('numbers')

    def test_strings(self):
        self.check('strings')

    def test_print(self):
        self.check('print')

    def test_blocks(self):
        self.check('blocks')

    def test_data(self):
        self.check('data')

    def test_procedures(self):
        self.check('procedures')

    def test_arrays(self):
        self.check('arrays')

    def test_errors(self):
        self.check('errors')

    def test_files(self):
        self.check('files')

    def test_graphics(self):
        self.check('graphics')

    def test_input(self):
        self.check('input')

    def test_statements(self):
        self.check('statements')


if __name__ == '__main__':
    unittest.main()
